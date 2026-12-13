"""Paired evaluation of frozen archives. No optimizer or saved per-example features."""
import csv
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.nn.functional import linear

from fcl.adapter_factors import install_factors
from research.stat_ablation.oat import lda
from research.stat_ablation.oat_oracle import accuracy, oracle, train_features, test_features
from research.stat_ablation.oat_replay import packed
from research.stat_ablation.runtime import build, setup
from research.stat_ablation.statistics import merge
from reports.transport_width_20261206.replay import choose_weights, fit, nested_basis
from design import configure
from forward import exclusive, factor_path, origin, PLAN
from heads import FIELDS, count, export
from safety import ROOT, guard

REFERENCE = Path(os.environ['MIRROR'])
# Ordinary indices are inherited from the frozen forward evaluator.
EXTRA = {8: ('alpha', 3), 9: ('partial', 5)}
SCHEDULE = (2, 3, 4, 8, 9, 6, 5)
CELLS = ('actual', 'center', 'scatter', 'joint', 'one_step', 'common', 'cohort')


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(observed, expected, key):
    bad = {k: (observed[k], v) for k, v in expected.items() if observed[k] != v}
    if bad:
        raise ValueError((key, bad))


def archives(i, seed, arm, roster):
    controls = {int(r['stage']): {k: int(r[k]) for k in (*FIELDS, 'new_within_hits')}
                for r in read_csv(REFERENCE / f'table_{4 if i in EXTRA else i}.csv')
                if r['head'] == 'lda' and int(r['seed']) == seed and r['arm'] == arm}
    assert sorted(controls) == list(range(1, 11))
    paths = {}
    for t in range(2, 11):
        if i in EXTRA:
            condition, lane = EXTRA[i]
            base = Path(os.environ['SOURCE_ARCHIVE' if t <= 4 else 'PREVIOUS'])
            path = base / str(lane) / f'factors_{t:02d}.pt'
        else:
            path = factor_path(i, t)
        receipt = json.loads(path.with_name(f'stage{t:02d}.json').read_text())
        assert receipt['seed'] == seed
        if i in (2, 3):
            assert receipt['task'] == t
            recorded = receipt[arm]
        else:
            assert receipt['stage'] == t and receipt['arm'] == arm and receipt['basis'] == 'rrs'
            recorded = receipt['counts']
        if i in EXTRA:
            assert receipt['condition'] == condition
            assert receipt['roster'] == (list(roster[t]) if t in roster else None)
            controls[t] = {k: recorded[k] for k in FIELDS}
        else:
            check(controls[t], {k: recorded[k] for k in FIELDS}, (i, t, 'receipt'))
        assert path.is_file()
        paths[t] = path
    return controls, paths


def advance(packets, pre, post, prev, transported, cpt):
    """Original OAT64 centers and Full scatter, keeping both maps for inspection."""
    basis = nested_basis()
    state, *_, (T, _) = merge(packets, prev, basis[:, :64].contiguous(),
                               mode='full', return_map=True)
    pairs = []
    for (x, y), (z, labels) in zip(pre, post, strict=True):
        assert torch.equal(y, labels)
        pairs.append((x.double(), z.double() - x.double()))
    weights, band, _ = choose_weights(pairs, prev)
    A, b = fit(pairs, basis, None if math.isinf(band) else weights)[0][64]
    means = torch.cat((transported @ A.T + b, state['means'][-cpt:]))
    return state, means, (A, b, T)


def client_projection(pre, post, A, b, errors, seed, t):
    """The shuffled comparisons condition on the same fitted map and residuals."""
    residual = torch.cat([z.double() - x.double() @ A.T - b
                          for (x, _), (z, _) in zip(pre, post, strict=True)])
    labels = torch.cat([y for _, y in post])
    sizes = [len(y) for _, y in post]
    common = residual.mean(0)
    by_class = [(labels == c).nonzero().flatten() for c in labels.unique()]
    gen = torch.Generator().manual_seed(20261213 + 100 * seed + t)

    def energy(r):
        centered = torch.stack([x.mean(0) - common for x in r.split(sizes)])
        _, s, vt = torch.linalg.svd(centered, full_matrices=False)
        basis = vt[s > s.max() * 1e-10]
        assert len(basis) <= len(sizes) - 1
        return [float((e @ basis.T).square().sum() / e.square().sum()) for e in errors], len(basis)

    real, rank = energy(residual)
    shuffled, conditional = [], []
    for _ in range(16):
        shuffled.append(energy(residual[torch.randperm(len(labels), generator=gen)])[0])
        order = torch.arange(len(labels))
        for idx in by_class:
            order[idx] = idx[torch.randperm(len(idx), generator=gen)]
        assert torch.equal(labels[order], labels)
        conditional.append(energy(residual[order])[0])
    out = dict(clients=len(sizes), contrast_rank=rank)
    for j, label in enumerate(('total', 'step')):
        out[f'{label}_real'] = real[j]
        out[f'{label}_shuffle'] = sum(x[j] for x in shuffled) / 16
        out[f'{label}_conditional'] = sum(x[j] for x in conditional) / 16
    return out


def contrasts(prev, truth_prev, state, mu, truth, maps, pre, post, seed, t, cpt):
    A, b, T = maps
    S = state['scatter']
    U = truth['scatter']
    fresh = truth['means']
    assert torch.equal(truth['counts'], state['counts'])
    assert torch.equal(mu[-cpt:], fresh[-cpt:])
    step_mu = torch.cat((truth_prev['means'] @ A.T + b, mu[-cpt:]))
    step_S = S + T @ (truth_prev['scatter'] - prev['scatter']) @ T.T
    step_S = (step_S + step_S.T) / 2
    if t == 2:
        assert torch.equal(mu, step_mu) and torch.equal(S, step_S)
    e = (fresh - mu)[:-cpt]
    step_e = (fresh - step_mu)[:-cpt]
    common = e.mean(0).expand_as(e)
    cohort = e.reshape(t - 1, cpt, -1).mean(1).repeat_interleave(cpt, dim=0)
    parts = [float(v.square().sum() / e.square().sum()) for v in (common, cohort - common, e - cohort)]
    assert abs(sum(parts) - 1) < 1e-10
    diag = dict(mean_l2=float(e.norm(dim=1).mean()),
                step_mean_l2=float(step_e.norm(dim=1).mean()),
                scatter_relative=float((S - U).norm() / U.norm()),
                step_scatter_relative=float((step_S - U).norm() / U.norm()),
                common_energy=parts[0], between_energy=parts[1], within_energy=parts[2],
                **client_projection(pre, post, A, b, (e, step_e), seed, t))

    def shifted(delta):
        return torch.cat((mu[:-cpt] + delta, mu[-cpt:]))
    cells = dict(actual=(mu, S), center=(fresh, S), scatter=(mu, U), joint=(fresh, U),
                 one_step=(step_mu, step_S), common=(shifted(common), S), cohort=(shifted(cohort), S))
    assert tuple(cells) == CELLS
    return cells, diag


def evaluate(z, y, cells, n_train, cut, control, key):
    x = z.float().cuda()
    rows = []
    for name, (m, S) in cells.items():
        _, w, b = lda(m, S, n_train)
        logits = linear(x, w.float().cuda(), b.float().cuda()).cpu()
        assert logits.isfinite().all()
        if name == 'actual':
            base = logits.argmax(1) == y
        result = count(logits, y, cut, base)
        if name == 'actual':
            check(result, control, key)
        for kind in ('old', 'new'):
            assert result[kind+'_hits'] - control[kind+'_hits'] == result[kind+'_gain'] - result[kind+'_loss']
        rows.append(dict(**key, cell=name, **result))
    return rows


def check_endpoint(rows):
    label = {('transported', 'transported'): 'actual', ('fresh', 'transported'): 'center',
             ('transported', 'fresh'): 'scatter', ('fresh', 'fresh'): 'joint'}
    found = set()
    for rec in read_csv(REFERENCE / 'ENDPOINT.csv'):
        if rec['arm'] == 'equal' and rec['head'] == 'lda':
            name = label[rec['center'], rec['scatter']]
            obs = next(r for r in rows if r['stage'] == 10 and r['cell'] == name)
            check(obs, {k: int(rec[k]) for k in (*FIELDS, 'new_within_hits')}, name)
            found.add(name)
    assert found == set(label.values())


@torch.no_grad()
def replay(i):
    data, seed, arm = PLAN[4 if i in EXTRA else i]
    condition = EXTRA[i][0] if i in EXTRA else 'default'
    source = origin(data, seed)
    os.environ.update(STUDY_ROOT=str(source), TORCH_HOME=str(source/'cache'))
    clock = json.loads((ROOT/'clock.json').read_text())
    clock['deadline'] -= 180
    p = build(clock)
    cpt = p.cfg['cpt']
    assert p.cfg['seed'] == seed and p.cfg['rank'] == 32 and p.cfg['alpha'] == .05
    assert p.cfg['route']['mode'] == 'rrs' and p.cfg['clients'] == 10 and p.cfg['head_rank'] == 64
    p.out = ROOT
    os.environ['STUDY_ROOT'] = str(ROOT)
    cp = torch.load(source/'src/runs/rrs_shared/T1.pt', map_location='cpu', weights_only=False)
    assert cp['identity'] == p.identity and cp['config'] == p.cfg
    assert cp['state']['merges'] == [0] and cp['state']['task'] == 1
    p.model.add_head(cpt)
    p.model.load_state_dict(cp['model'], strict=True)
    for k, a in p.model.adapters.items():
        a.merged = cp['merged_flags'][k]
        assert a.merged
    p.model.eval()
    prev = truth_prev = cp['state']['stat_branches']['full']
    means = prev['means']
    roster = configure(p, condition) if i in EXTRA else {}
    controls, paths = archives(i, seed, arm, roster)
    cm = torch.tensor(cp['state']['stages'][0]['branch_readouts']['full']['confusion'])
    check(controls[1], accuracy(cm, cpt), (i, 1))
    key = dict(dataset=data, seed=seed, arm=arm, condition=condition)
    rows = [dict(**key, stage=1, cell=name, **controls[1], old_gain=0, old_loss=0, new_gain=0, new_loss=0)
            for name in CELLS]
    del cp
    metrics = []
    loaded = 0
    for t in range(2, 11):
        guard()
        start = time.time()
        p.budget()
        pre = train_features(p, t)
        payload = torch.load(paths[t], map_location='cpu', weights_only=True)
        assert payload['task'] == t and len(payload['layers']) == 12
        install_factors(p.model, payload, t)
        post = train_features(p, t)
        packets = packed(p, pre, post, t)
        state, mu, maps = advance(packets, pre, post, prev, means, cpt)
        assert int(state['counts'].sum()) == sum(len(p.ids('train', j)) for j in range(t))
        # Only the evaluator reads old images. No fresh state enters advance().
        groups = [train_features(p, j) for j in range(1, t)] + [post]
        _, truth, _ = oracle(p, groups)
        loaded += int(state['counts'].sum()) + len(p.ids('train', t-1))
        cells, diag = contrasts(prev, truth_prev, state, mu, truth, maps, pre, post, seed, t, cpt)
        z, y = test_features(p, t)
        part = evaluate(z, y, cells, state['counts'].sum(), (t-1)*cpt, controls[t], dict(**key, stage=t))
        rows.extend(part)
        metrics.append(dict(**key, stage=t, **diag))
        prev, means, truth_prev = state, mu, truth
        for a in p.model.adapters.values():
            a.merge()
        del groups, pre, post, packets, cells, z, y
        export(ROOT/f'counts_{i}.csv', rows)
        export(ROOT/f'errors_{i}.csv', metrics)
        print('checked', i, t, [r['hits'] for r in part], round(time.time()-start, 2), time.time())
    assert p.accesses == dict(train_loaded=loaded, test_loaded=sum(controls[t]['samples'] for t in range(2, 11)))
    if i == 2:
        check_endpoint(rows)
    final = torch.load(paths[10].with_name('latest.pt'), map_location='cpu', weights_only=False, mmap=True)
    assert final['state']['merges'] == list(range(10))
    err = max(float((a.base.weight.cpu() - final['model'][f'backbone.blocks.{k}.attn.qkv.base.weight']).abs().max())
              for k, a in p.model.adapters.items())
    assert err == 0.
    export(ROOT/f'verified_{i}.csv', [dict(**key, checked_stages=10, qkv_max_abs=err,
           **p.accesses, prior_endpoint_cells=4 if i == 2 else 0)])
    print('verified', i, p.accesses, guard(), time.time())


if __name__ == '__main__':
    assert __debug__, 'Verification requires assertions'
    handles = exclusive()
    setup()
    for index in SCHEDULE:
        if not (ROOT/f'verified_{index}.csv').exists():
            print('begin', index, guard(), time.time())
            replay(index)
            torch.cuda.empty_cache()
    print('complete', guard(), time.time())
