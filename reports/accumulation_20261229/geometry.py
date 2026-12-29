"""Construct task-end increments without changing the client trajectory."""

import numpy as np


def construct(f, residuals, shuffled, A):
    """Use the joint Frobenius metric after mapping each B block through A."""
    f, r, x, A = (np.asarray(t, dtype=np.float64) for t in (f, residuals, shuffled, A))
    if (f.ndim != 3 or r.shape != (5,) + f.shape or x.shape != (4,) + f.shape
            or A.ndim != 3 or 2 * len(A) != len(f) or A.shape[1] != f.shape[2]):
        raise ValueError("incompatible block or round shapes")
    if not all(np.isfinite(t).all() for t in (f, r, x, A)):
        raise ValueError("non-finite increment or basis")

    # Blocks 2j and 2j+1 share A[j]. Contract the short rank axis first.
    gram = [a.dot(a.T) for a in A]

    def dual(t):
        return np.stack([block.dot(gram[i // 2]) for i, block in enumerate(t)])

    def dot(a, dual_b):
        return float(np.einsum("ijk,ijk->", a, dual_b))

    def norm(t):
        return float(np.sqrt(max(dot(t, dual(t)), 0.)))

    def split(t, ref, dual_ref, ref_sq):
        coefficient = dot(t, dual_ref) / ref_sq
        orth = t - coefficient * ref
        length = norm(orth)
        if not np.isfinite(length) or length <= 1e-12 * np.sqrt(ref_sq) * max(1., abs(coefficient)):
            raise ArithmeticError("degenerate orthogonal component, comparison unavailable")
        return coefficient, orth, length

    df = dual(f)
    ff = dot(f, df)
    if not np.isfinite(ff) or ff <= 0:
        raise ArithmeticError("zero or invalid reference norm")
    total = r.sum(axis=0)
    w = f + total
    alpha, _, orth_length = split(w, f, df, ff)
    s = float(norm(w) / np.sqrt(ff))
    arms = dict(FF=f, FW=w, Early=f + r[:2].sum(axis=0), Late=f + r[2:].sum(axis=0),
                Last=f + r[-1], Norm=s * f, G125=1.25 * f, G150=1.5 * f, G200=2. * f)
    for j, delta in enumerate(x, 1):
        # Adding f has no effect on the perpendicular component.
        _, orth, length = split(delta, f, df, ff)
        arms[f"X{j}"] = alpha * f + (orth_length / length) * orth

    rr = np.empty((5, 5))
    for j, row in enumerate(r):
        dj = dual(row)
        for i in range(j + 1):
            rr[i, j] = rr[j, i] = dot(r[i], dj)
    lengths = np.sqrt(np.maximum(rr.diagonal(), 0.))
    if not np.isfinite(rr).all() or rr.trace() <= 0:
        raise ArithmeticError("undefined cumulative energy ratio")
    cosines = [[float(np.clip(rr[i, j] / (a * b), -1., 1.)) if a and b else None
                for j, b in enumerate(lengths)] for i, a in enumerate(lengths)]

    # Round the actual increments, then remeasure against rounded FF and FW
    # in float64. Normalize axial errors by total target length to allow a
    # zero target projection. Orthogonal errors use the target orthogonal norm.
    def rounded(key):
        return arms[key].astype(np.float32).astype(np.float64)

    ref, target = rounded("FF"), rounded("FW")
    dr = dual(ref)
    rr0 = dot(ref, dr)
    if rr0 <= 0:
        raise ArithmeticError("reference vanished after float32 conversion")
    coeff, _, perp = split(target, ref, dr, rr0)
    size = norm(target)
    errors = {"Norm": abs(norm(rounded("Norm")) / size - 1.)}
    for key in ("X1", "X2", "X3", "X4"):
        value = rounded(key)
        c, _, p = split(value, ref, dr, rr0)
        errors[key] = float(max(abs(c - coeff) * np.sqrt(rr0) / size,
                                abs(p / perp - 1.), abs(norm(value) / size - 1.)))
    if not all(np.isfinite(e) and e <= 1e-5 for e in errors.values()):
        raise ArithmeticError(f"float32 geometry check failed: {errors}")
    info = dict(s=s, alpha=alpha, rho=float(dot(total, dual(total)) / rr.trace()),
                cosines=cosines, round_norms=lengths.tolist(), fp32_errors=errors)
    return arms, info
