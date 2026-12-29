"""Distance and gate witnesses for a shared old-class moment constraint.

Only NumPy is needed. Inputs are in the original, row-wise score coordinates,
already centered across classes. cov is the *old-only pooled within-class*
covariance in those coordinates, not the covariance of the old centers.
"""
import numpy as np


def _geometry(points, mu, cov, kappa, ridge):
    x, m, c = (np.asarray(a, dtype=np.float64) for a in (points, mu, cov))
    if x.ndim != 2 or m.ndim != 2 or min(m.shape) < 1:
        raise ValueError("need (n,d) points and at least one old center")
    d = m.shape[1]
    if x.shape[1] != d or c.shape != (d, d):
        raise ValueError("incompatible score dimensions")
    if not all(np.isfinite(a).all() for a in (x, m, c, kappa, ridge)):
        raise ValueError("non-finite input")
    if kappa < 0 or ridge < 0 or np.trace(c) < 0:
        raise ValueError("invalid threshold, ridge or covariance")
    v = (c + c.T) * 0.5 + np.eye(d) * (ridge * np.trace(c) / d + 1e-10)
    # Translate all points by the same origin before whitening. Keeping the
    # map allows the lower-bound witness to be checked in original scores.
    origin = m.mean(axis=0)
    t = np.linalg.solve(np.linalg.cholesky(v), np.eye(d))
    y, z = (x - origin).dot(t.T), (m - origin).dot(t.T)
    # In exact arithmetic T V T' = I. Bound any departure using the Frobenius
    # norm plus a floating-point guard for the two matrix products. This is a
    # numerical safety margin, not formal interval arithmetic.
    eps = np.finfo(np.float64).eps
    err = (np.linalg.norm(t.dot(v).dot(t.T) - np.eye(d))
           + 16 * eps * d * np.linalg.norm(np.abs(t).dot(np.abs(v)).dot(np.abs(t.T))))
    if not np.isfinite(err) or err >= 1:
        raise ArithmeticError("unreliable whitening")
    scale = max(1., np.max(np.abs(m)), np.max(np.abs(x), initial=0.))
    pad = 64 * eps * (d + len(m)) * (1. + scale * np.sqrt(d) * np.linalg.norm(t))
    return x, m, v, t, y, z, err, pad


def _simplex(a):
    """Project each row onto the probability simplex."""
    u = np.sort(a, axis=1)[:, ::-1]
    shift = ((np.cumsum(u, axis=1) - 1.) / np.arange(1, a.shape[1] + 1))
    w = np.maximum(a - shift.max(axis=1, keepdims=True), 0.)
    return w / w.sum(axis=1, keepdims=True)


def _bounds(y, z, err, pad, kappa, refine):
    # For ANY feasible barycenter c, ||y-c|| is an upper bound. For ANY
    # unit normal u, u'y - max_j u'z_j is a lower bound. The optimizer just
    # tightens these certificates. No convergence assumption is needed.
    n, k = len(y), len(z)
    lo, hi = np.zeros(n), np.full(n, np.inf)
    normal = np.zeros_like(y)
    if not n:
        return lo, hi, normal
    active = np.arange(n)
    nearest = (2 * y.dot(z.T) - (z * z).sum(axis=1)).argmax(axis=1)
    w = np.eye(k)[nearest]
    prev = w
    lipschitz = np.linalg.eigvalsh(z.dot(z.T))[-1]
    for it in range(513):
        target = y[active]
        residual = target - w.dot(z)
        length = np.linalg.norm(residual, axis=1)
        u = residual / np.where(length > 0, length, 1.)[:, None]
        lower = ((u * target).sum(axis=1) - u.dot(z.T).max(axis=1) - pad)
        lower /= np.sqrt(1. + err)
        upper = (length + pad) / np.sqrt(1. - err)
        improved = lower > lo[active]
        normal[active[improved]] = u[improved]
        lo[active] = np.maximum(lo[active], lower)
        hi[active] = np.minimum(hi[active], upper)
        if lipschitz <= 0 or it == 512:
            break
        gap = hi[active] - lo[active]
        keep = gap > 1e-8 * (1. + hi[active])
        if not refine:
            keep &= (lo[active] <= kappa) & (hi[active] > kappa)
        if not keep.any():
            break
        active = active[keep]
        # Accelerated projected steps. Only the projected iterates supply
        # upper bounds, never the unconstrained extrapolation.
        a = w[keep] + (it / (it + 3.)) * (w[keep] - prev[keep])
        prev = w[keep]
        w = _simplex(a + (y[active] - a.dot(z)).dot(z.T) / lipschitz)
    if not np.isfinite(hi).all() or not np.all(lo <= hi):
        raise ArithmeticError("inconsistent distance bounds")
    return lo, hi, normal


def check(points, mu, cov, kappa=2.0, ridge=1e-4):
    """Bracket distance to the convex hull in whitened score coordinates.

    A point permits a strictly positive correction iff D > kappa. Count
    lo > kappa as feasible, hi <= kappa as excluded, and all others as
    unresolved. Intervals stop tightening once the threshold is decided.
    This does not test a cap on the increment or simultaneous feasibility.
    """
    _, _, _, _, y, z, err, pad = _geometry(points, mu, cov, kappa, ridge)
    lo, hi, _ = _bounds(y, z, err, pad, kappa, False)
    return {"lo": lo, "hi": hi}


def shared(points, mu, cov, kappa=2.0, ridge=1e-4):
    """Return one common feasible (v, b), applied as points @ v + b.

    Pass only eligible calibration points. The candidate unit normals
    come from the individual points and their mean. Among these candidates
    choose the largest number of positive responses, breaking ties by the
    mean positive response and then input order. The zero fallback is also
    feasible. This is a lower bound on attainable opening count, not a fit
    to required score margins or a guarantee on future accuracy.
    """
    x, m, cov_r, t, y, z, err, pad = _geometry(points, mu, cov, kappa, ridge)
    if not len(x):
        return np.zeros(m.shape[1]), 0.
    y = np.vstack((y.mean(axis=0), y))
    _, _, normals = _bounds(y, z, err, pad, kappa, True)
    vs = normals.dot(t)
    norm = np.sqrt(np.maximum(0., (vs.dot(cov_r) * vs).sum(axis=1)))
    vs = vs / np.where(norm > 0, norm, 1.)[:, None]
    var = (vs.dot(cov_r) * vs).sum(axis=1)
    bias = -vs.dot(m.T).max(axis=1) - kappa * np.sqrt(np.maximum(0., var)) - pad
    response = np.maximum(x.dot(vs.T) + bias, 0.)
    counts = (response > 0).sum(axis=0)
    if not counts.max():
        return np.zeros(m.shape[1]), 0.
    best = int(np.lexsort((np.arange(len(vs)), -response.mean(axis=0), -counts))[0])
    v, b = vs[best], float(bias[best])
    slack = np.max(m.dot(v)) + b + kappa * np.sqrt(max(0., float(v.dot(cov_r).dot(v))))
    if not np.isfinite(slack) or slack > 0:
        raise ArithmeticError("failed common-direction feasibility check")
    return v, b
