"""Reference server-side equations, using only arrays supplied by the caller.

No training or network calls. All operands in this illustration are float64.
The deployed candidate and the actual optimizer would need a separate FP32 check.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh, null_space
from scipy.optimize import milp, Bounds, LinearConstraint


def make_pool(a0, packets, history, ridge):
    """a0: r by d, packets: k decoded d by d Grams scaled as in original RRS."""
    a0 = np.asarray(a0, float)
    packets = np.asarray(packets, float)
    h = np.asarray(history, float)
    r, d = a0.shape
    if r > d or ridge <= 0 or not np.allclose(a0 @ a0.T, np.eye(r), atol=1e-5):
        raise ValueError("Need the positive RRS regularizer and a row-orthonormal basis")
    # Symmetric retraction removes storage round-off, without reordering coordinates.
    w, v = eigh(a0 @ a0.T)
    a0 = (v * (1 / np.sqrt(w))) @ v.T @ a0
    s = packets.sum(axis=0)
    m = h + ridge * np.eye(d)
    weak = eigh(a0 @ s @ a0.T, a0 @ m @ a0.T, subset_by_index=[0, 0])[1][:, 0]
    weak /= np.linalg.norm(weak)
    null = null_space(a0)
    proposals = []
    cols = [a0.T]
    dim = d - r
    if dim:
        restricted = null.T @ m @ null
        for packet in packets:
            value, v = eigh(null.T @ packet @ null, restricted,
                            subset_by_index=[dim-1, dim-1])
            if value[0] <= 0:
                continue
            u = null @ v[:, 0]
            u /= np.linalg.norm(u)
            unit = u.copy()
            q = np.column_stack(cols)
            for _ in range(2):
                unit -= q @ (q.T @ unit)
            if np.linalg.norm(unit) <= 1e-9:
                # A dependent but distinct direction may still be a useful rotation.
                if any(abs(u @ other) > 1-1e-10 for other in proposals):
                    continue
            else:
                cols.append((unit / np.linalg.norm(unit))[:, None])
            proposals.append(u)
    pool = np.column_stack(cols)
    z0 = np.eye(pool.shape[1], r)
    choices = [z0]
    c, g = pool.T @ h @ pool, pool.T @ s @ pool

    def energy(z, mat):
        return float(np.sum(z * (mat @ z)))

    h0, s0 = energy(z0, c), energy(z0, g)
    for u in proposals:
        q = pool.T @ u
        for n in (64, 32, 16, 8, 4, 2):
            for sign in (-1, 1):
                theta = sign * np.pi/n
                z = z0 + np.outer((np.cos(theta)-1)*(z0 @ weak) + np.sin(theta)*q, weak)
                if energy(z, c) > h0 + 1e-9*max(1, h0):
                    continue
                if energy(z, g) < .99*s0 - 1e-9*max(1, s0):
                    continue
                assert np.allclose(z.T @ z, np.eye(r), atol=1e-8)
                choices.append(z)
    return pool, choices, c


def equalized_step(gradient, lr=1., eps=1e-8):
    """Task start, B=0, zero Adam moments. A has orthonormal rows."""
    proposal = -lr * gradient / (np.abs(gradient) + eps)
    u, s, vt = np.linalg.svd(proposal, full_matrices=False)
    cutoff = np.finfo(np.float32).eps * max(proposal.shape[-2:]) * s[..., :1]
    keep = s > cutoff
    polar = np.einsum('...ik,...k,...kj->...ij', u, keep, vt, optimize=False)
    if not np.isfinite(polar).all():
        raise ArithmeticError('nonfinite polar factor')
    scale = np.linalg.norm(proposal, axis=(-2, -1)) / np.sqrt(np.maximum(1, keep.sum(-1)))
    return polar * scale[..., None, None], scale


@dataclass
class Table:
    gain: np.ndarray             # candidates by evaluated client
    self_gain: np.ndarray        # each client uses only its own step
    capacity: np.ndarray         # nuclear norm inside this basis times radius
    ceiling: np.ndarray          # Ky Fan r envelope in the wider pool
    history: np.ndarray          # summed Q/V response per candidate
    gain_matrix: np.ndarray      # candidates by evaluated client by updating client


def score_layer(choices, c, f, q, weights, lr=1., eps=1e-8):
    """f and q: client x block (Q and V) x output dimension x pool width."""
    f, q = np.asarray(f, float), np.asarray(q, float)
    p = np.asarray(weights, float)
    assert f.shape == q.shape and f.ndim == 4 and len(f) == len(p)
    assert np.all(p >= 0) and np.isclose(p.sum(), 1.)
    r = choices[0].shape[1]
    assert f.shape[-2] >= r
    raw, projected, hist = [], [], []
    radius = np.zeros(f.shape[1])
    for z in choices:
        d, amp = equalized_step(f @ z, lr, eps)
        radius = np.maximum(radius, amp.max(0))
        current = q @ z
        pair = -np.einsum('ibdr,jbdr->ij', current, d, optimize=True)
        fed = np.einsum('j,jbdr->bdr', p, d)
        check = -np.einsum('ibdr,bdr->i', current, fed)
        assert np.allclose(pair @ p, check)
        raw.append(pair)
        projected.append(np.linalg.svd(current, compute_uv=False).sum(-1))
        hist.append(np.sum((fed @ (z.T @ c @ z))*fed))
    cross = np.stack(raw)
    cap = np.stack(projected) @ radius
    ceiling = np.linalg.svd(q, compute_uv=False)[..., :r].sum(-1) @ radius
    own = np.diagonal(cross, axis1=-2, axis2=-1)
    gain = cross @ p
    tol = 1e-8 * np.maximum(1., ceiling)
    assert np.all(cap <= ceiling + tol)
    assert np.all(np.abs(gain) <= cap + tol) and np.all(np.abs(own) <= cap + tol)
    return Table(gain, own, cap, ceiling, np.array(hist), cross)


def solve(tables, weights, mode="floor", seconds=60):
    """One choice per layer. The default returns original RRS on invalid data or timeout."""
    p = np.asarray(weights, float)
    assert len(tables) and np.all(p > 0) and np.isclose(p.sum(), 1)
    if mode not in ("floor", "average", "self"):
        raise ValueError("Unknown comparison")
    base = [0] * len(tables)
    b = sum(t.ceiling for t in tables)
    if not np.all(np.isfinite(b)) or np.any(b <= 0):
        return base, "degenerate"
    gain = np.vstack([t.gain for t in tables])
    self_gain = np.vstack([t.self_gain for t in tables])
    risk = np.concatenate([t.history for t in tables])
    n = len(gain)
    if not all(np.isfinite(v).all() for v in (gain, self_gain, risk)):
        return base, "invalid"
    u0 = sum(t.gain[0] for t in tables)
    h0 = sum(t.history[0] for t in tables)
    constraints = []
    start = 0
    for layer in tables:
        row = np.zeros(n + 1)
        row[start:start+len(layer.gain)] = 1
        constraints.append(LinearConstraint(row, 1, 1))
        start += len(layer.gain)
    # The average guard and aggregate history guard are common to all ablations.
    magnitude = max(1e-14, np.abs(gain @ p).max())
    constraints.append(LinearConstraint(np.r_[gain @ p, 0.] / magnitude,
                                        (u0 @ p) / magnitude, np.inf))
    risk_scale = max(1e-14, np.abs(risk).max())
    # Allow only round-off scale changes in the accumulated response guard.
    h_limit = h0 + 1e-7 * max(h0, 1e-14)
    constraints.append(LinearConstraint(np.r_[risk, 0.] / risk_scale, -np.inf, h_limit / risk_scale))
    target = self_gain if mode == "self" else gain
    constraints.append(LinearConstraint(np.c_[(target / b).T, -np.ones(len(p))], 0, np.inf))
    objective = np.r_[-gain @ p / magnitude, 0.] if mode == "average" else np.r_[np.zeros(n), -1.]
    sol = milp(objective, integrality=np.r_[np.ones(n), 0],
               bounds=Bounds(np.r_[np.zeros(n), -1.], np.ones(n+1)),
               constraints=constraints, options={"time_limit": seconds, "mip_rel_gap": 1e-9})
    if not sol.success:
        return base, "no_optimum"
    choice = []
    offset = 0
    for layer in tables:
        vals = sol.x[offset:offset+len(layer.gain)]
        choice.append(int(np.argmax(vals)))
        offset += len(vals)
    new = sum(t.gain[j] for t, j in zip(tables, choice))
    new_h = sum(t.history[j] for t, j in zip(tables, choice))
    if new @ p < u0 @ p - 1e-9*magnitude or new_h > h_limit + 1e-12*risk_scale:
        return base, "guard"
    if mode == 'average':
        improves = new @ p > u0 @ p + 1e-9*magnitude
    else:
        target0 = sum(t.self_gain[0] for t in tables) if mode == 'self' else u0
        target1 = sum(t.self_gain[j] for t, j in zip(tables, choice)) if mode == 'self' else new
        improves = min(target1/b) > min(target0/b) + 1e-9
    return (choice, "selected") if improves else (base, "no_gain")


def decompose(tables, choice):
    cap = sum(t.capacity[c] for t, c in zip(tables, choice))
    own = sum(t.self_gain[c] for t, c in zip(tables, choice))
    net = sum(t.gain[c] for t, c in zip(tables, choice))
    upper = sum(t.ceiling for t in tables)
    if np.any(upper <= 0):
        raise ValueError("An undefined relative score cannot be interpreted")
    return np.stack([(upper-cap)/upper, (cap-own)/upper, (own-net)/upper, net/upper], axis=-1)
