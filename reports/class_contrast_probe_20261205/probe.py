"""Offline class-contrast audit on archived ImageNet-R RRS trajectories."""

import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from fcl.adapter_factors import install_factors
from fcl.math import rrs
from research.aggregation_utility.selection import candidate_pool
from research.route_compare_20261102.frame import reference_frame
from research.route_compare_20261102.pilot import split_support_query
from research.rrs_compression.codec import encode, decode
from research.stat_ablation.oat_backfill import maximum_delta
from research.stat_ablation.runtime import build, setup
from research.transfer_validation.frozen_stage import restore_model


LAYERS = ('2', '6', '11')


def count_classes(groups, labels, task, classes):
    return torch.stack([torch.bincount(torch.tensor([labels[i]-task*classes for i in g],
                         dtype=torch.long), minlength=classes) for g in groups])


def graph_audit(counts):
    def describe(threshold):
        observed = (counts >= threshold).long()
        overlap = observed.T @ observed
        seen = set(range(len(overlap)))
        sizes = []
        while seen:
            component = {seen.pop()}
            while True:
                adjacent = {j for j in seen if any(overlap[i, j] > 0 for i in component)}
                if not adjacent:
                    break
                component.update(adjacent)
                seen.difference_update(adjacent)
            sizes.append(len(component))
        sizes.sort(reverse=True)
        return dict(components=sizes, rank=len(overlap)-len(sizes),
                    direct=int(torch.triu(overlap >= 1, diagonal=1).sum()),
                    repeated=int(torch.triu(overlap >= 2, diagonal=1).sum()),
                    connected_pairs=sum(n*(n-1)//2 for n in sizes),
                    multiclass_clients=int((observed.sum(1) >= 2).sum()))

    n = counts.double()
    laplacian = torch.diag(n.sum(0)) - n.T @ (n / n.sum(1, keepdim=True).clamp_min(1))
    values = torch.linalg.eigvalsh(laplacian).clamp_min(0)
    values = values[values > values.max()*1e-10]
    mass = values / values.sum()
    low, high = (float(values[0]), float(values[-1])) if len(values) else (0., 0.)
    return dict(images=int(counts.sum()), min1=describe(1), min5=describe(5),
                effective_rank=float((-mass.xlogy(mass).sum()).exp()) if len(mass) else 0.,
                positive_min=low, positive_max=high)


def forward_descriptors(pilot, groups, split, task):
    """Generate the same token Grams as RRS and collect image-level means."""
    adapters = {key: pilot.model.adapters[key] for key in LAYERS}
    dim = next(iter(adapters.values())).A.shape[1]
    gram = {key: torch.zeros(dim, dim, dtype=torch.float64) for key in LAYERS}
    cfg = pilot.cfg['rrs_compression']
    features, labels = {key: [] for key in LAYERS}, []
    group_sizes = []

    def hook(key):
        def capture(_module, inputs):
            features[key].append(inputs[0][:, 1:, :].mean(1).cpu().double())
        return capture

    hooks = [adapter.register_forward_pre_hook(hook(key)) for key, adapter in adapters.items()]
    try:
        for ids in groups:
            group_sizes.append(len(ids))
            if not ids:
                continue
            for adapter in adapters.values():
                adapter.collect = split == 0
                adapter.stat = torch.zeros(dim, dim, device=pilot.device, dtype=torch.float64) if split == 0 else None
                adapter.tokens = 0
            for x, y in pilot.loader(pilot.raw[split], ids, pilot.cfg['batch']):
                pilot.budget()
                pilot.model.backbone.forward_features(pilot.test_tf(x.to(pilot.device)))
                labels.append(y - task*pilot.cfg['cpt'])
            if split == 0:
                for key, adapter in adapters.items():
                    assert adapter.tokens == 196*len(ids)
                    packed = encode(adapter.stat, rank=cfg['rank'], mode=cfg['mode'])
                    gram[key] += decode(packed)[0]
    finally:
        for handle in hooks:
            handle.remove()
        for adapter in adapters.values():
            adapter.collect, adapter.stat = False, None
    return gram, {k: torch.cat(v) for k, v in features.items()}, torch.cat(labels), group_sizes


def discrimination(x, labels, sizes, classes):
    """Class scatter after an intercept, or after one intercept per client."""
    indicators = F.one_hot(labels, classes).to(x.dtype)
    result = []
    for groups in ((len(x),), sizes):
        cross = x.new_zeros(x.shape[1], classes)
        laplacian = x.new_zeros(classes, classes)
        for xk, yk in zip(x.split(groups), indicators.split(groups), strict=True):
            if len(xk):
                yk = yk - yk.mean(0)
                cross += (xk-xk.mean(0)).T @ yk
                laplacian += yk.T @ yk
        plus = torch.linalg.pinv(laplacian, hermitian=True, rtol=1e-10)
        d = cross @ plus @ cross.T
        result.append((d+d.T)/2)
    return result


def exposure(a, metric):
    return float((a * (metric @ a)).sum())


def top(matrix, rank):
    return torch.linalg.eigh((matrix+matrix.T)/2).eigenvectors[:, -rank:]


def match_exposure(utility, history, reference):
    """Solve the trace-constrained spectral problem in the common Euclidean frame."""
    rank = reference.shape[1]
    target = exposure(reference, history)
    tol = 1e-9*max(abs(target), 1e-12)

    def at(multiplier):
        return top(utility-multiplier*history, rank)

    original = at(0.)
    if abs(exposure(original, history)-target) <= tol:
        return original
    lo, hi = -1., 1.
    for _ in range(28):
        low, high = at(lo), at(hi)
        if exposure(low, history) >= target-tol and exposure(high, history) <= target+tol:
            break
        lo, hi = 2*lo, 2*hi
    else:
        raise ArithmeticError('Failed to bracket the original exposure')
    for _ in range(48):
        mid = (lo+hi)/2
        candidate = at(mid)
        gap = exposure(candidate, history)-target
        if abs(gap) <= tol:
            return candidate
        if gap > 0:
            lo, low = mid, candidate
        else:
            hi, high = mid, candidate
    # A repeated eigenvalue can jump across the desired trace. Interpolate
    # aligned frames continuously and re-orthogonalize before measuring it.
    u, _, vh = torch.linalg.svd(high.T @ low)
    high = high @ u @ vh
    lo, hi = 0., 1.
    for _ in range(56):
        mid = (lo+hi)/2
        candidate = torch.linalg.qr((1-mid)*low+mid*high).Q
        gap = exposure(candidate, history)-target
        if abs(gap) <= tol:
            return candidate
        if gap > 0:
            lo = mid
        else:
            hi = mid
    raise ArithmeticError('Failed to match historical exposure')


def readout(support, labels, test, test_labels, basis, classes):
    train, target = support @ basis, test @ basis
    center = train.mean(0)
    counts = torch.bincount(labels, minlength=classes)
    totals = torch.bincount(test_labels, minlength=classes)
    assert bool((counts>0).all()) and bool((totals>0).all())
    prototypes = (F.one_hot(labels, classes).double().T @ train)/counts[:, None]
    scores = F.normalize(target-center, dim=1) @ F.normalize(prototypes-center, dim=1).T
    truth = scores.gather(1, test_labels[:, None]).squeeze(1)
    wrong = scores.masked_fill(F.one_hot(test_labels, classes).bool(), -torch.inf).max(1).values
    correct = scores.argmax(1) == test_labels
    hits = torch.bincount(test_labels[correct], minlength=classes)
    margins = F.one_hot(test_labels, classes).double().T @ (truth-wrong)
    return dict(balanced_acc=float((hits/totals.double()).mean()),
                macro_margin=float((margins/totals).mean()), n=len(test_labels))


def compare(s, h, archived, x, y, sizes, test, yt, classes, *, solver_control=False, extra_basis=None):
    rank = len(archived)
    xa, _ = rrs(s, h, rank)
    qa = torch.linalg.qr(xa.double().T).Q
    qr = torch.linalg.qr(archived.double().T).Q
    error = float(((qa-qr @ (qr.T@qa)).square().sum()/rank).sqrt())
    if error > 2e-5:
        raise ArithmeticError(f'Archived RRS projector mismatch: {error}')
    pool, _, _ = candidate_pool(s, h, xa, 2*rank)
    frame, reference, _ = reference_frame(pool, xa)
    s0, h0 = frame.T @ s @ frame, frame.T @ h @ frame
    current_base, historical_base = exposure(reference, s0), exposure(reference, h0)
    x, test = x @ frame, test @ frame
    global_d, adjusted_d = discrimination(x, y, sizes, classes)
    outputs = {}
    strengths = (.25, .125, .0625, .03125)
    arms = [('rrs', None, ()), ('pooled', global_d, strengths), ('adjusted', adjusted_d, strengths)]
    if solver_control:
        arms.append(('solver_only', None, (0.,)))
    if extra_basis is not None:
        arms.append(('logdet', None, ()))
    for name, d, weights in arms:
        basis, used = reference, 0.
        diagnostics = {}
        accepted = False
        if d is not None and float(d.trace()) <= 1e-12:
            weights = ()
        for strength in weights:
            utility = s0/s0.trace()
            if strength:
                utility = utility + strength*d/d.trace()
            estimate = match_exposure(utility, h0/h0.trace(), reference)
            if exposure(estimate, s0) >= .99*current_base:
                basis, used, accepted = estimate, strength, True
                break
        if name == 'solver_only' and not accepted:
            raise ArithmeticError('Unlabeled solver arm did not satisfy the shared coverage guard')
        if name == 'logdet':
            basis, diagnostics = extra_basis(s0, h0, reference, x, y, global_d, classes)
        torch.testing.assert_close(basis.T@basis, torch.eye(rank, dtype=basis.dtype), atol=1e-10, rtol=1e-10)
        historical_error = exposure(basis, h0)/historical_base - 1
        assert abs(historical_error) < 1e-7
        current_ratio = exposure(basis, s0)/current_base
        match = float(((basis-reference @ (reference.T@basis)).square().sum()/rank).sqrt())
        outputs[name] = dict(**readout(x, y, test, yt, basis, classes), rank=rank,
                             history_rel_error=historical_error, current_ratio=current_ratio,
                             strength=used, projector_shift=match, **diagnostics,
                             **{key:exposure(basis, metric)/float(metric.trace())
                                for key, metric in (('pooled_capture', global_d), ('adjusted_capture', adjusted_d))})
    return dict(archive_error=error, history_trace=historical_base, current_trace=current_base, arms=outputs)


def self_check():
    rng = torch.Generator().manual_seed(20261205)
    x = torch.randn((16, 8), generator=rng, dtype=torch.float64)
    y = torch.arange(16) % 3
    d = discrimination(x, y, [7, 9], 3)[1]
    changed = x + torch.tensor([1.]*7+[-4.]*9)[:, None]
    torch.testing.assert_close(d, discrimination(changed, y, [7, 9], 3)[1])
    single = torch.tensor([0]*7+[1]*9)
    assert int(discrimination(x, single, [7, 9], 3)[1].count_nonzero()) == 0
    h = torch.diag(torch.arange(1, 9, dtype=torch.float64))
    a = torch.eye(8, dtype=torch.float64)[:, [1, 4, 6]]
    u = match_exposure(x.T@x, h, a)
    assert abs(exposure(u, h)-exposure(a, h)) < 1e-7


@torch.inference_mode()
def main(extra_basis=None):
    setup()
    self_check()
    root = Path(os.environ['INPUT_ROOT'])
    solver_control = os.environ.get('ADD_SOLVER_CONTROL') == '1'
    clock = {'deadline': time.time()+22*60}
    with Path('receipts.jsonl').open('x') as stream:
        for lane in ('1a', 'next/1c'):
            os.environ['STUDY_ROOT'] = str(root/lane)
            p = build(clock)
            assert p.cfg['alpha'] == .05 and p.cfg['rank'] == 32
            saved = root/lane/'src/runs/rrs_shared'
            start = restore_model(p, saved/'T1.pt')
            history = {k:start['history'].raw[k] for k in LAYERS}
            classes = p.cfg['cpt']
            seed = p.cfg['seed']
            for task in range(p.cfg['tasks']):
                complete = p.manifest['partitions']['train'][task]
                support = complete if task == 0 else split_support_query(
                    p.manifest, task, p.cfg['clients'], classes, p.cfg['route']['split_seed'])[0]
                counts = [count_classes(group, p.manifest['labels']['train'], task, classes)
                          for group in (complete, support)]
                record = dict(seed=seed, stage=task+1, complete=graph_audit(counts[0]),
                              support=graph_audit(counts[1]))
                if 1 <= task <= 4:
                    factors = torch.load(saved/f'factors_{task+1:02d}.pt', weights_only=True)
                    s, x, y, sizes = forward_descriptors(p, support, 0, task)
                    _, test, yt, _ = forward_descriptors(p, [p.ids('test', task)], 1, task)
                    for key in LAYERS:
                        print(f'checking seed={seed} stage={task+1} layer={key}', flush=True)
                    record['layers'] = {key:compare(s[key], history[key], factors['layers'][key][0],
                                                    x[key], y, sizes, test[key], yt, classes,
                                                    solver_control=solver_control,
                                                    extra_basis=extra_basis) for key in LAYERS}
                    for key in LAYERS:
                        history[key] = history[key]+s[key]
                    install_factors(p.model, factors, task+1)
                    for adapter in p.model.adapters.values():
                        adapter.merge()
                    if task == 4:
                        record['t5_anchor_max_abs'] = maximum_delta(p.model, saved/'T5.pt')['max_abs']
                        assert record['t5_anchor_max_abs'] == 0
                stream.write(json.dumps(record, allow_nan=False)+'\n')
                stream.flush()
                print(f'seed={seed} stage={task+1} completed', flush=True)
            del p
    print('completed', flush=True)


if __name__ == '__main__':
    main()
