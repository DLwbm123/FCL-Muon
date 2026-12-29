"""Query-only correction feasibility using the frozen base score geometry."""

import numpy as np

if __package__:
    from . import region
else:
    import region


def _scale(w, S, n_old):
    # Compute all old/new standard deviations without materializing a
    # (n_old, n_new, d) tensor or subtracting nearly equal quadratic forms.
    ws = w.dot(S)
    variances = np.stack([
        np.einsum("ij,ij->i", w[n_old:] - wi, ws[n_old:] - si)
        for wi, si in zip(w[:n_old], ws[:n_old])
    ])
    tol = 64 * np.finfo(float).eps * w.shape[1] * (
        1. + np.max(np.linalg.norm(w, axis=1)) * np.max(np.linalg.norm(ws, axis=1)))
    if not np.isfinite(variances).all() or variances.min() < -tol:
        raise ValueError("invalid old/new variance")
    return float(np.median(np.sqrt(np.maximum(variances, 0.))))


def run(F, y, candidates, M, S, w, b, n_old):
    """Return absolute counts per candidate, using only current Q and old moments.

    yes, maybe and no partition U. The last includes failures of the cap.
    shared_fixed counts actual corrections on U, shared_fixed_cap restricts
    those corrections to U passing the safety-margin cap. shared_slack is the
    maximum left-hand side of the regularized historical constraints.
    """
    kappa, ridge = 2., 1e-4
    F, M, S, w, b = (np.asarray(a, dtype=np.float64) for a in (F, M, S, w, b))
    y = np.asarray(y)
    n, C = F.shape
    d = w.shape[1]
    if (not 0 < n_old < C or w.shape != (C, d) or b.shape != (C,)
            or S.shape != (d, d) or M.shape != (C, d) or y.shape != (n,)):
        raise ValueError("incompatible score, class or moment dimensions")
    if not all(np.isfinite(a).all() for a in (F, M, S, w, b, y)):
        raise ValueError("non-finite score, moment or label")
    if np.any((y < n_old) | (y >= C) | (y != np.floor(y))):
        raise ValueError("expected global new-class labels")

    S = .5 * (S + S.T)
    u = _scale(w, S, n_old)
    epsilon = u * 1e-6
    old, new = F[:, :n_old], F[:, n_old:]
    J = ((new.argmax(axis=1) + n_old == y) & (F.argmax(axis=1) != y))
    under_cap = (u > 0.) & (old.max(axis=1) - new.max(axis=1) + epsilon <= u)
    masks = {}
    union = np.zeros(n, dtype=bool)
    for arm, scores in candidates.items():
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != F.shape or not np.isfinite(scores).all():
            raise ValueError("invalid candidate score array")
        masks[arm] = J & (scores.argmax(axis=1) == y)
        union |= masks[arm]

    # F alone supplies the score coordinates for every candidate. Use the
    # same centering on the affine score map to project old moments into h.
    h = F - F.mean(axis=1, keepdims=True)
    L = w - w.mean(axis=0)
    mu = M[:n_old].dot(L.T) + (b - b.mean())
    cov = L.dot(S).dot(L.T)
    cov = .5 * (cov + cov.T)
    regularized = cov + np.eye(C) * (ridge * np.trace(cov) / C + 1e-10)
    bounds = region.check(h[union], mu, cov, kappa, ridge)
    yes, maybe = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    yes[union] = bounds["lo"] > kappa
    maybe[union] = (bounds["lo"] <= kappa) & (bounds["hi"] > kappa)

    out = {}
    for arm, U in masks.items():
        cap = U & under_cap
        certain = int(np.sum(cap & yes))
        unresolved = int(np.sum(cap & maybe))
        # Fit one direction on cap-eligible points only. A common positive
        # response need not be large enough to reverse the actual prediction.
        v, offset = region.shared(h[cap], mu, cov, kappa, ridge)
        v, offset = u * v, u * offset
        sd = np.sqrt(max(0., float(v.dot(regularized).dot(v))))
        slack = float(mu.dot(v).max() + offset + kappa * sd)
        if not np.isfinite(slack) or slack > 0:
            raise ArithmeticError("scaled direction violates old constraints")
        corrected = F[U].copy()
        corrected[:, n_old:] += np.clip(h[U].dot(v) + offset, 0., u)[:, None]
        fixed = corrected.argmax(axis=1) == y[U]
        count = int(U.sum())
        out[arm] = {
            "U": count, "cap": int(cap.sum()),
            "yes": certain, "maybe": unresolved, "no": count - certain - unresolved,
            "shared_fixed": int(fixed.sum()),
            "shared_fixed_cap": int(np.sum(fixed & under_cap[U])),
            "shared_slack": slack, "u": u, "epsilon": epsilon,
        }
    return out
