"""Only current training observations and the preceding deployable state."""
import math
import torch

from research.stat_ablation.oat import lda
from research.stat_ablation.statistics import merge
from reports.transport_width_20261206.replay import choose_weights, fit, nested_basis

GRID = [(p, a) for p in (1., .5, 0.) for a in (False, True)]


def name(power, angular):
    return {1.: 'lda', .5: 'root', 0.: 'iso'}[power] + ('_angle' if angular else '')


def advance(packets, older, current, previous, transported, cpt):
    """Match the archived client trajectory. No candidate feeds the next state."""
    basis = nested_basis()
    state, *_ = merge(packets, previous, basis[:, :64].contiguous(), mode='full')
    if previous is None:
        return state, state['means']
    pairs = []
    for (x, y), (z, labels) in zip(older, current, strict=True):
        assert torch.equal(y, labels)
        pairs.append((x.double(), z.double() - x.double()))
    weights, band, _ = choose_weights(pairs, previous)
    a, b = fit(pairs, basis, None if math.isinf(band) else weights)[0][64]
    return state, torch.cat((transported @ a.T + b, state['means'][-cpt:]))


def metrics(state):
    s = state['scatter'].double() / state['counts'].sum()
    eye = torch.eye(len(s), dtype=s.dtype, device=s.device)
    eigen, vec = torch.linalg.eigh(s + (.1*s.diagonal().mean()+1e-6)*eye)
    assert eigen.min() > 0
    return {p: (vec * eigen.pow(-p)) @ vec.T if p else eye for p in (1., .5, 0.)}


def head(means, precision, angular):
    center = means.mean(0)
    v = means-center
    w = v @ precision
    sq = (v*w).sum(1)
    if angular:
        assert sq.min() > 0
        w = w / sq.sqrt()[:, None]
        sq = torch.ones_like(sq)
    return w, -.5*sq - w @ center


def allocate(labels, n, seed, task, client):
    g = torch.Generator().manual_seed(960000+seed*10000+task*100+client)
    folds = torch.full_like(labels, -1)
    for c in labels.unique(sorted=True):
        ix = (labels == c).nonzero().flatten()
        order = torch.randperm(len(ix), generator=g)
        folds[ix[order]] = (torch.arange(len(ix)) + int(torch.randint(n, (), generator=g))) % n
    assert (folds >= 0).all()
    return folds


def local_packet(z, y, cpt):
    num = torch.bincount(y, minlength=cpt)
    sums = z.new_zeros((cpt, z.shape[1]), dtype=torch.double).index_add_(0, y, z.double())
    return num, sums


def proxy(older, state, old, seed, task, cpt=20):
    cut = len(old)
    assert cut == cpt*(task-1)
    clients = [(x.double(), y.long(), allocate(y.long(), 5, seed, task, k))
               for k,(x,y) in enumerate(older)]
    assert all(int(y.min()) >= cut and int(y.max()) < cut+cpt for _,y,_ in clients)
    operators = metrics(state)
    counts = {g: torch.zeros(4, dtype=torch.long) for g in GRID}
    support = []
    for fold in range(5):
        packets = [local_packet(x[f!=fold], y[f!=fold]-cut, cpt) for x,y,f in clients]
        number, sums = (torch.stack(blocks).sum(0) for blocks in zip(*packets,strict=True))
        assert number.min() > 0
        support.append(int(number.min()))
        means = torch.cat((old, sums / number[:, None]))
        heads = {(p,a):head(means, operators[p], a) for p,a in GRID}
        _, base_w, base_b = lda(means, state['scatter'], state['counts'].sum())
        for x,y,f in clients:
            z, target = x[f==fold], y[f==fold]
            if not len(z):
                continue
            for g,(w,b) in heads.items():
                s = z @ w.T + b
                pred = s.argmax(1)
                if g == (1.,False):
                    assert torch.equal((z @ base_w.T + base_b).argmax(1), pred)
                counts[g] += torch.tensor([len(z), (pred==target).sum(),
                                          (s[:,cut:].argmax(1)+cut==target).sum(), (pred<cut).sum()])
    result = []
    for g, totals in counts.items():
        n, hits, inside, cross = totals.tolist()
        assert n == sum(len(z) for z,_ in older) and hits <= inside and cross+hits <= n
        result.append(dict(seed=seed, stage=task, arm=name(*g), samples=n, hits=hits,
                           new_within_hits=inside, new_to_old=cross, other_new=n-hits-cross,
                           min_support=min(support)))
    return result
