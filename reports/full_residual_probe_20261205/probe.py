"""Measure whether Full fit residuals predict held-out old-class drift."""

import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from fcl.adapter_factors import install_factors
from research.stat_ablation.runtime import build, setup
from research.stat_ablation.statistics import fp32, merge
from research.transfer_validation.frozen_stage import restore_model


def forward(pilot, inputs):
    return torch.cat([
        F.normalize(pilot.model.backbone.forward_features(batch)[:, 0], dim=1)
        for batch in inputs
    ])


def images(pilot, split, ids):
    batches, labels = [], []
    for x, y in pilot.loader(pilot.raw[split], ids, 32):
        batches.append(pilot.test_tf(x.to(pilot.device)))
        labels.append(y)
    return batches, torch.cat(labels).to(pilot.device)


def select_samples(pilot, task):
    rng = torch.Generator().manual_seed(7605 + 100 * pilot.cfg['seed'] + task)
    clients = pilot.manifest['partitions']['train'][task - 1]
    count = sum(map(len, clients))
    # Preserve the empirical client weights up to integer rounding.
    selected = []
    for client in clients:
        take = min(len(client), max(1, round(768 * len(client) / count)))
        selected.append([client[i] for i in torch.randperm(len(client), generator=rng)[:take]])
    labels = pilot.manifest['labels']['test']
    old_count = (task - 1) * pilot.cfg['cpt']
    old = [[i for i in pilot.ids('test', c // pilot.cfg['cpt']) if labels[i] == c]
           for c in range(old_count)]
    test = [group[i] for group in old for i in torch.randperm(len(group), generator=rng)[:6]]
    assert all(old) and all(labels[i] < old_count for i in test)
    return selected, test


class FullFit:
    """The affine part of Full, including its pooled FP32 moments and ridge."""

    def __init__(self, x, sizes, projection):
        self.blocks = (x.double() @ projection).split(sizes)
        self.sizes = sizes
        self.n = len(x)
        self.means = [fp32(h.mean(0)) for h in self.blocks]
        self.mean = sum(n * h for n, h in zip(sizes, self.means, strict=True)) / self.n
        gram = 0
        for n, h, mean in zip(sizes, self.blocks, self.means, strict=True):
            centered = h - h.mean(0)
            gram = gram + fp32(centered.T @ centered) + n * torch.outer(mean-self.mean, mean-self.mean)
        q = len(self.mean)
        ridge = .1 * gram.trace() / (self.n * q) + 1e-6
        self.system = gram + self.n * ridge * torch.eye(q, device=x.device, dtype=torch.float64)

    def fit(self, drift):
        blocks = drift.double().split(self.sizes)
        means = [fp32(d.mean(0)) for d in blocks]
        mean = sum(n * d for n, d in zip(self.sizes, means, strict=True)) / self.n
        cross = 0
        for n, h, hmean, d, dmean in zip(self.sizes, self.blocks, self.means, blocks, means, strict=True):
            local = (d-d.mean(0)).T @ (h-h.mean(0))
            cross = cross + fp32(local) + n * torch.outer(dmean-mean, hmean-self.mean)
        coef = torch.linalg.solve(self.system, cross.T)
        return coef, mean - self.mean @ coef


def check_full_fit():
    from research.stat_ablation.statistics import local_packet

    x = torch.randn(36, 12, device='cuda')
    y = x + .01 * torch.randn_like(x)
    projection = torch.eye(12, 5, device=x.device, dtype=torch.float64)
    classes = torch.arange(36, device=x.device) % 3
    packets = [local_packet(a, b, c, 3, projection, rank=5)[0] for a, b, c in
               zip(x.split((15, 21)), y.split((15, 21)), classes.split((15, 21)), strict=True)]
    _, _, _, _, (matrix, bias) = merge(packets, None, projection, return_map=True)
    coef, offset = FullFit(x, (15, 21), projection).fit(y.double() - x.double())
    torch.testing.assert_close(matrix, torch.eye(len(matrix), device=x.device) + coef.T @ projection.T,
                               atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(bias, offset, atol=1e-10, rtol=1e-10)


def rms(delta):
    return float(delta.square().mean().sqrt())


def probe_stage(pilot, task, old_head, factors, previous):
    clients, test = select_samples(pilot, task)
    sizes = [len(group) for group in clients if group]
    train, _ = images(pilot, 0, [i for group in clients for i in group])
    heldout, labels = images(pilot, 1, test)
    x, old = forward(pilot, train), forward(pilot, heldout)
    projection = pilot.R.to(device=x.device, dtype=torch.float64)
    w = old_head[0].to(device=x.device, dtype=torch.float64)
    w = w - w.mean(0)
    fit = FullFit(x, sizes, projection)
    h_train, h_old = x.double() @ projection, old.double() @ projection
    nclass = len(w)
    counts = torch.bincount(labels, minlength=nclass)
    assert len(counts) == nclass and bool((counts > 0).all())
    output = []
    for block in ('2', '6', '11'):
        a = factors['layers'][block][0].to(x.device)
        old_b = previous['layers'][block][2].double()
        direction = torch.linalg.svd(old_b, full_matrices=False).U[:, 0].float().to(x.device)
        weight = pilot.model.adapters[block].base.weight[-len(direction):]
        original = weight.clone()
        for row in (0, 4, 8, 12, 16, 20, 24, 28):
            delta = .25 * torch.outer(direction, F.normalize(a[row], dim=0))
            try:
                weight.copy_(original + delta)
                effective_norm = float((weight-original).norm())
                assert abs(effective_norm - .25) < 1e-5
                train_drift = forward(pilot, train).double() - x.double()
                test_drift = forward(pilot, heldout).double() - old.double()
            finally:
                weight.copy_(original)
            coef, bias = fit.fit(train_drift)
            train_residual = train_drift - h_train @ coef - bias
            test_residual = test_drift - h_old @ coef - bias
            test_logit_error = test_residual @ w.T
            class_errors = test_logit_error.new_zeros(nclass, nclass)
            class_errors.index_add_(0, labels, test_logit_error)
            record = dict(seed=pilot.cfg['seed'], stage=task, block=int(block), row=row,
                          current_n=len(x), old_n=len(old), update_norm=effective_norm,
                          raw_logit=rms(train_drift @ w.T), residual_logit=rms(train_residual @ w.T),
                          old_error_logit=rms(test_logit_error),
                          old_class_mean_error_logit=rms(class_errors / counts[:, None]),
                          raw_feature=rms(train_drift), residual_feature=rms(train_residual),
                          old_error_feature=rms(test_residual))
            assert all(torch.isfinite(torch.tensor(value)) for value in record.values())
            output.append(record)
        print(f"seed={pilot.cfg['seed']} stage={task} block={block} complete", flush=True)
    return output


@torch.inference_mode()
def main():
    setup()
    if limit := os.environ.get('ALLOC_MIB'):
        capacity = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(int(limit) * 2**20 / capacity)
    check_full_fit()
    run = Path(os.environ['INPUT_ROOT'])
    output = Path('receipts.jsonl')
    deadline = time.time() + 27*60
    lanes = (('1a', '4a'), ('next/1c', '4c'))
    first_seed = int(os.environ.get('FIRST_SEED', '0'))
    with output.open('x') as stream:
        for lane, cache in lanes[first_seed:]:
            os.environ['STUDY_ROOT'] = str(run / lane)
            pilot = build({'deadline': deadline})
            saved = run / lane / 'src/runs/rrs_shared'
            stage_one = restore_model(pilot, saved / 'T1.pt')
            full = stage_one['stat_branches']['full']
            head = stage_one['branch_heads']['full']
            previous = torch.load(saved / 'factors_01.pt', weights_only=True)
            for t in range(2, 6):
                pilot.budget()
                current = torch.load(saved / f'factors_{t:02d}.pt', weights_only=True)
                rows = probe_stage(pilot, t, head, current, previous)
                stream.write(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows))
                stream.flush()
                if t < 5:
                    replay = torch.load(run / 'next' / cache / f'cache{t:02d}.pt',
                                        map_location='cpu', mmap=True, weights_only=True)
                    full, w, b, _ = merge(replay['packets'], full, pilot.R, mode='full')
                    head = w, b
                    install_factors(pilot.model, current, t)
                    for adapter in pilot.model.adapters.values():
                        adapter.merge()
                    previous = current
            del pilot
    print('completed', flush=True)


if __name__ == '__main__':
    main()
