"""Cross-fitted, current-task-only transport diagnostics for a fixed encoder pair."""
import math

import torch
from research.stat_ablation.oat import lda, mahalanobis_min
from reports.transport_width_20261206.replay import choose_weights, fit, nested_basis

MODES = ('equal_weight', 'oat64')
BANDS = (12., 48., 192., 768., math.inf)
DRAWS = 16


def partitions(y, sizes, seed, stage):
    gen = torch.Generator(device='cpu').manual_seed(20261215 + 1000*seed + 10*stage)
    ids = torch.arange(len(y))
    by_y = [ids[y == c] for c in y.unique(sorted=True)]
    yield 'client', 0, ids
    for r in range(1, DRAWS + 1):
        yield 'random', r, torch.randperm(len(y), generator=gen)
        by_class = ids.clone()
        for idx in by_y:
            by_class[idx] = idx[torch.randperm(len(idx), generator=gen)]
        assert torch.equal(y[by_class], y)
        yield 'within_class', r, by_class


def folds(h, drift, weight, ids, sizes):
    """Use only each fold's complement in the first and second moments and ESS."""
    n, q = h.shape
    group = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    mask = torch.empty_like(group)
    mask[ids] = group
    train = mask[None, :] != torch.arange(len(sizes))[:, None]
    w = weight[:, None, :] * train[None].to(h.device)
    total = w.sum(-1)
    ess = total.square()/w.square().sum(-1)
    accepted = ess >= 10*q
    accepted[-1, :] = True
    index = accepted.int().argmax(dim=0)
    k = torch.arange(len(sizes), device=h.device)
    # A mode is either the all-ones map or the smallest eligible bandwidth.
    weights = torch.cat((w[-1], w[index, k]), dim=0)
    weights = weights / weights.sum(1, keepdim=True)
    hm, dm = weights @ h, weights @ drift
    wh = weights[:, None, :]*h.T[None]
    hh = wh @ h - hm[:, :, None]*hm[:, None, :]
    hd = wh @ drift - hm[:, :, None]*dm[:, None, :]
    ridge = .1*hh.diagonal(dim1=-2, dim2=-1).mean(-1)+1e-6
    coef = torch.linalg.solve(hh + ridge[:,None,None]*torch.eye(q, dtype=h.dtype, device=h.device), hd)
    intercept = dm - (hm[:, None, :] @ coef).squeeze(1)
    ordered_h = h[ids.to(h.device)]
    ordered_d = drift[ids.to(h.device)]
    pieces = []
    for j,(a,b) in enumerate(zip(ordered_h.split(sizes), ordered_d.split(sizes), strict=True)):
        # Both fits see exactly the same validation rows.
        v = torch.stack((coef[j], coef[j+len(k)]))
        u = torch.stack((intercept[j], intercept[j+len(k)]))
        pieces.append((a @ v + u[:, None, :] - b).square().sum((1,2)))
    result = torch.stack(pieces, dim=1)
    meta = torch.cat((ess[-1],ess[index,k])).view(2,-1)
    assert torch.isfinite(result).all()
    return result.cpu(), index.cpu(), meta.cpu(), coef, intercept


def checked_fold(x, d, sizes, previous, basis, index, coef, bias):
    """Compare one independent fold against the original adaptive fit."""
    pairs = [(a,b) for a,b in zip(x.split(sizes), d.split(sizes), strict=True)][1:]
    w, band, _ = choose_weights(pairs, previous)
    assert band == BANDS[int(index[0])]
    a,b = fit(pairs, basis, None if math.isinf(band) else w)[0][64]
    xx = x[:sizes[0]]
    direct = xx @ a.T + b - xx
    batched = (xx @ basis[:, :64]) @ coef[len(sizes)].cpu() + bias[len(sizes)].cpu()
    err = float((direct-batched).abs().max())
    # Archived equal-weight packets round their local means and products to FP32.
    assert err < (1e-5 if math.isinf(band) else 1e-8), err
    return err


@torch.no_grad()
def diagnose(pre, post, previous, key, device='cuda'):
    x = torch.cat([a for a,_ in pre]).double()
    y = torch.cat([b for _,b in pre])
    d = torch.cat([a for a,_ in post]).double()-x
    assert torch.equal(y, torch.cat([b for _,b in post]))
    sizes = [len(a) for a,_ in pre]
    assert len(sizes)==10 and min(sizes)>0 and sum(sizes)==len(y)
    basis = nested_basis()
    h = (x @ basis[:, :64]).to(device)
    md = mahalanobis_min(x, *lda(previous['means'], previous['scatter'], previous['counts'].sum()))
    weight = torch.stack([(((768-md)/(2*s)).clamp(-700,700)).exp() if math.isfinite(s)
                          else torch.ones_like(md) for s in BANDS]).to(device)
    drift = d.to(device)
    total = float(d.square().sum())
    assert total > 0
    rows, clients = [], []
    for kind, r, ids in partitions(y, sizes, key['seed'], key['stage']):
        sse, index, ess, coef, bias = folds(h, drift, weight, ids, sizes)
        if kind == 'client':
            err = checked_fold(x, d, sizes, previous, basis, index, coef, bias)
            for slot, (part, labs) in enumerate(zip(d.split(sizes),y.split(sizes), strict=True)):
                den = float(part.square().sum())
                band = BANDS[int(index[slot])]
                clients.append(dict(**key,slot=slot,n=len(labs),classes=len(labs.unique()),
                     raw_ss=den, equal_weight_ss=float(sse[0,slot]),oat64_ss=float(sse[1,slot]),
                     oat_band=band if math.isfinite(band) else 'uniform',oat_ess=float(ess[1,slot])))
        for j, mode in enumerate(MODES):
            residual = float(sse[j].sum())
            rows.append(dict(**key,mode=mode,group=kind,draw=r,n=len(y),raw_ss=total,
                             residual_ss=residual,ratio=residual/total))
    return rows,clients,err
