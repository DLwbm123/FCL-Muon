"""Training-side calculations only. No history images or test features."""
import torch
from research.stat_ablation.statistics import codec_matrix, fp32

DT = torch.float64
DIM, WIDTH, CLASSES = 768, 64, 20


def fixed_features(reference, current, P):
    rows = []
    for (z, y), (_, labels) in zip(reference, current, strict=True):
        assert torch.equal(y, labels)
        rows.append(torch.cat([torch.ones(len(z), 1, dtype=DT), z.double() @ P], 1))
    return rows


def increment(anchors, pre, post):
    """One equal-weight ridge fit from the 64 variable coordinates, with intercept."""
    parts = []
    for h, (x, y), (z, labels) in zip(anchors, pre, post, strict=True):
        assert torch.equal(y, labels)
        u, v = h[:, 1:], z.double() - x.double()
        hm, dm = u.mean(0), v.mean(0)
        hc, dc = u - hm, v - dm
        parts.append((len(h), fp32(hm), fp32(dm), fp32(hc.T @ hc), fp32(dc.T @ hc)))
    total = sum(p[0] for p in parts)
    hm = sum(n*h for n, h, *_ in parts) / total
    dm = sum(n*d for n, _, d, *_ in parts) / total
    hh = sum(A + n*torch.outer(h-hm, h-hm) for n,h,_,A,_ in parts)
    dh = sum(B + n*torch.outer(d-dm, h-hm) for n,h,d,_,B in parts)
    ridge = .1 * hh.trace() / (total * WIDTH) + 1e-6
    U = torch.linalg.solve(hh + total*ridge*torch.eye(WIDTH, dtype=DT), dh.T).T
    return torch.cat([(dm-U@hm)[:, None], U], 1), float(ridge)


def joint_packet(z, labels, h, M):
    q = torch.cat([z.double() - h @ M.T, h], 1)
    n = torch.bincount(labels, minlength=CLASSES).double()
    assert len(n) == CLASSES
    center = torch.zeros(CLASSES, q.shape[1], dtype=DT)
    center.index_add_(0, labels, q)
    center /= n.clamp_min(1)[:, None]
    residual = q-center[labels]
    dense = residual.T @ residual
    cov = {'fd': dense}
    for tag, rank in (('F', 64), ('F57', 57)):
        compressed, wire, _ = codec_matrix(dense, rank)
        assert len(wire) == 44+4*(1+rank)*q.shape[1]
        cov[tag] = compressed
    return n, fp32(center), cov


def append(state, items, anchors, M, start):
    """Globally center within classes. Store only counts, means, and pooled scatter."""
    rows = [joint_packet(z, y-start, h, M)
            for (z, y), h in zip(items, anchors, strict=True)]
    counts = sum(c for c, _, _ in rows)
    assert (counts > 0).all()
    center = sum(c[:, None]*m for c,m,_ in rows)/counts[:, None]
    correction = sum((m-center).T @ (c[:, None]*(m-center)) for c,m,_ in rows)
    cov = {tag: correction + sum(pack[tag] for _,_,pack in rows)
           for tag in ('F', 'F57', 'fd')}
    if state is None:
        assert start == 0
        return counts, center, cov
    n, mu, previous = state
    assert len(n) == start
    return torch.cat([n,counts]), torch.cat([mu,center]), {k: previous[k]+v for k,v in cov.items()}


def project(state, M):
    counts, mu, S = state
    L = torch.cat([torch.eye(DIM, dtype=DT), M], 1)
    means = mu @ L.T
    scatters = {}
    for k, v in S.items():
        s = L @ v @ L.T
        scatters[k] = .5*(s+s.T)
        assert torch.isfinite(s).all()
    return counts, means, scatters
