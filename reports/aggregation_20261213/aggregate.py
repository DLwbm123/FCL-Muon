"""Deterministic aggregation from local displacements and projected moments.

Every block takes actual endpoint displacements D (K,d,r), local per-token
second moments C (K,r,r) in the SAME A coordinates and an output memory H
(d,m), including the current round's starting B. Use one simplex across blocks.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize


def product(a,b):
    """Use explicit double-precision contraction independently of the local BLAS backend."""
    return np.einsum('...ij,...jl->...il',a,b,optimize=False)


def compact(x):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    active = s > (s[0]*max(x.shape)*np.finfo(float).eps if s.size else 0.)
    return u[:, active], s[active, None] * vt[active, :]


def complement(q, x):
    return x-product(q,product(q.T,x))


def distortion(d, c, out):
    e = out[None, :, :]-d
    return (product(e,c)*e).sum(axis=(1, 2))


@dataclass
class Geometry:
    d: np.ndarray
    c: np.ndarray
    basis: np.ndarray
    avg: np.ndarray
    fixed: np.ndarray
    u0: np.ndarray
    l: np.ndarray
    f: np.ndarray
    exact_dimension: bool


def prepare(d, c, memory, p):
    d, c, memory = [np.asarray(a, dtype=float) for a in (d, c, memory)]
    k, width, rank = d.shape
    assert c.shape == (k, rank, rank) and memory.shape[0] == width and k == len(p)
    assert all(np.isfinite(v).all() for v in (d,c,memory))
    assert np.allclose(c, c.swapaxes(-2,-1), atol=1e-11, rtol=1e-11)
    assert np.linalg.eigvalsh(c).min() >= -1e-10*max(1., np.abs(c).max())
    avg = np.einsum('k,kij->ij', p, d)
    h, _ = compact(memory)
    z = complement(h, avg)
    u0, l = compact(z)
    f = complement(h,product(product(d,c),l.T))
    # Projection twice reduces roundoff in tall rank-deficient complements.
    f = complement(h, f)
    # Conservative sufficient condition. The span of all f_i has at most k*r' columns.
    exact_dimension = width-h.shape[1] >= (k+1)*u0.shape[1]
    return Geometry(d,c,h,avg,avg-z,u0,l,f,exact_dimension)


def support(b, weights):
    """Polar optimum for one dual mixture. Return unscaled client reductions."""
    if not b.l.size:
        return b.avg.copy(), np.zeros(len(weights)), 0., True
    m = np.einsum('k,kij->ij', weights, b.f)
    left, s, vt = np.linalg.svd(m, full_matrices=False)
    polar = product(left,vt)
    gain = 2*np.einsum('kij,ij->k', b.f, polar-b.u0)
    bound = 2*float(s.sum()-np.sum(b.u0*m))
    unique = s[-1] > 1e-12*max(1e-100, s[0])
    return b.fixed+product(polar,b.l), gain, bound, bool(unique)


def inspect(blocks, candidate):
    """Evaluate the actual finite quadratic and the two equality residuals."""
    base = np.zeros(len(blocks[0].d))
    updated = np.zeros_like(base)
    gram = cross = 0.
    for b, y in zip(blocks, candidate, strict=True):
        base += distortion(b.d,b.c,b.avg)
        updated += distortion(b.d,b.c,y)
        g = product(b.avg.T,b.avg)
        gram = max(gram, float(np.linalg.norm(product(y.T,y)-g)/max(np.linalg.norm(g),1e-100)))
        cross = max(cross, float(np.linalg.norm(product(b.basis.T,y-b.avg))/max(np.linalg.norm(b.avg),1e-100)))
    return base, base-updated, gram, cross


def pairing(inputs, weights, candidate):
    """Weighted score on an arbitrary *fixed* input metric (e.g. held-out C).

    The projected covariance energy is an upper bound on common improvement
    for any output retaining the historical projection. Its numerical estimate
    uses a pseudoinverse and is diagnostic only, not the acceptance criterion.
    """
    p = np.asarray(weights, dtype=float)
    assert np.all(p>0) and abs(p.sum()-1)<1e-10
    blocks = [prepare(*block, p) for block in inputs]
    base, gains, gram, cross = inspect(blocks, candidate)
    signal = cost = energy = 0.
    for b, out in zip(blocks, candidate, strict=True):
        change = out-b.avg
        mean = np.einsum('k,kij->ij',p,b.c)
        cov = np.einsum('k,kij->ij',p,product(b.d-b.avg,b.c-mean))
        signal += 2*float(np.sum(change*cov))
        cost += float(np.sum(change*product(change,mean)))
        h = complement(b.basis,cov)
        ev, vec = np.linalg.eigh(mean)
        active = ev > max(0., ev[-1])*mean.shape[0]*np.finfo(float).eps
        projected = product(h,vec[:,active])
        energy += float(np.sum(projected**2 / ev[active]))
    return dict(weighted_baseline=float(p@base), weighted_gain=float(p@gains),
                matched_term=signal, response_cost=cost, paired_upper=energy,
                identity_residual=abs(signal-cost-float(p@gains)), gram=gram, cross=cross)


def aggregate(inputs, weights, *, mean_only=False, fp32=False):
    """Solve the dual and accept only with explicit finite-step checks.

    mean_only=True is the sample-weighted ablation with identical Gram constraints.
    The max-min variant returns FedAvg for ties, numerical ambiguity or an open gap.
    A rank-deficient dual mixture may need a separate primal recovery routine.
    """
    p = np.asarray(weights, dtype=float)
    assert np.all(p>0) and abs(p.sum()-1) < 1e-10
    blocks = [prepare(*block, p) for block in inputs]
    reference = [b.avg.copy() for b in blocks]
    base = inspect(blocks, reference)[0]
    # A client at zero distortion already attains the nonnegative minimum.
    if (float(p@base) if mean_only else base.min()) <= 0.:
        return reference, dict(status='no_strict_gain', pre=base.tolist(),
            candidate_gain=np.zeros_like(p).tolist(), min_gain=0., avg_gain=0.,
            upper=0., gap_over_baseline=0., gram=0., cross=0.,
            same_dim_sufficient=all(b.exact_dimension for b in blocks))
    scale = max(1e-30, float(p@base))
    def evaluate(a):
        gains, upper = np.zeros_like(p), 0.
        directions, full = [], True
        for b in blocks:
            y, gain, value, ok = support(b, a)
            gains += gain
            upper += value
            directions.append(y)
            full &= ok
        return directions, gains, upper, full

    def obj(a):
        _, gains, upper, _ = evaluate(a)
        return upper/scale, gains/scale

    a = p.copy()
    opt_ok = True
    if not mean_only and len(p)>1 and obj(a)[0]>1e-11:
        eq = dict(type='eq', fun=lambda w: w.sum()-1, jac=lambda w: np.ones_like(w))
        fit = minimize(obj, a, method='SLSQP', jac=True, constraints=eq,
                       bounds=[(0,1)]*len(a), options=dict(ftol=1e-13, maxiter=150))
        a = np.maximum(0.,fit.x)
        opt_ok = bool(fit.success and np.isfinite(a).all() and a.sum()>0)
        a = a/a.sum() if opt_ok else p
    y, linear, upper, unique = evaluate(a)
    if fp32:
        y = [x.astype('f').astype(float) for x in y]
    base, reductions, gram, cross = inspect(blocks,y)
    low = float(reductions@p if mean_only else reductions.min())
    gap = (upper-low)/scale
    tol = 1e-5 if fp32 else 1e-8
    reason = 'selected'
    if not opt_ok or not np.isfinite([low,gap,gram,cross]).all():
        reason = 'numerical'
    elif upper/scale<=1e-10:
        reason = 'no_strict_gain'
    elif not unique:
        reason = 'singular_dual'
    elif max(gram,cross)>tol or np.max(np.abs(linear-reductions))/scale>tol:
        reason = 'invariant'
    elif low/scale<=1e-10 or abs(gap)>1e-5:
        reason = 'not_certified'
    stats = dict(status=reason, same_dim_sufficient=all(b.exact_dimension for b in blocks),
                 dual=a.tolist(), pre=base.tolist(), candidate_gain=reductions.tolist(),
                 min_gain=float(reductions.min()), avg_gain=float(p@reductions),
                 upper=upper, gap_over_baseline=gap, gram=gram, cross=cross)
    return (y if reason=='selected' else reference), stats
