"""Local projected update in the fixed RRS coordinates. No fitting on V or old images."""
import math
import numpy as np
import torch

from research.adamw_combined.pilot import AdamAdapter
from reports.adamw_equal_spectrum_20261207.run import EqualStep, flatten_step, weight_norm

ARMS = ("E", "D", "H", "U", "X")
CHANNELS = ("nonzero", "rank_loss", "fallback", "target", "realized", "norm_error",
            "angle_from_E", "angle_to_D", "projection_residual", "cross_residual",
            "uniform_cosine_error", "beyond_D", "old_energy", "old_energy_E",
            "proposal_dist2", "equal_dist2", "protected_change2", "free_change2")


def tr(x):
    return x.diagonal(dim1=-2, dim2=-1).sum(-1)


def inner(x, y):
    return (x*y).sum((-2, -1))


def mul(v, x):
    return v[..., None, None]*x


def normalized(C, label, seed, t):
    eig, vec = torch.linalg.eigh((C+C.mT)*.5)
    assert torch.isfinite(eig).all()
    assert (eig[:, 0] >= -1e-8 * eig[:, -1].abs()).all()
    cut = eig.mean(-1) + eig[:, -1]*1e-10
    keep = eig > cut[:, None]
    ranks = keep.sum(-1)
    P = (vec*keep[:, None, :])@vec.mT
    random = []
    rows = []
    for i, k in enumerate(ranks.tolist()):
        rng = np.random.default_rng(202612170 + 10000*seed + 100*t + i)
        V, _ = np.linalg.qr(rng.normal(size=(C.size(-1), k)), mode="reduced")
        X = torch.from_numpy(V@V.T).to(C)
        random.append(X)
        denom = float(tr(C[i]))
        rows.append(dict(seed=seed, stage=t, layer=label[i], rank=k, trace=denom,
                         captured=float(tr(P[i]@C[i]))/denom if denom else 0.,
                         random_captured=float(tr(X@C[i]))/denom if denom else 0.,
                         max_eigenvalue=float(eig[i, -1]), mean_eigenvalue=float(eig[i].mean())))
    return P, torch.stack(random), rows


def geometry(G, P):
    eye = torch.eye(P.size(-1), device=P.device, dtype=P.dtype)
    R = eye-P
    assert (P@P-P).abs().max() < 1e-8
    K = R@torch.linalg.solve(P+R@G@R, R)
    return P, G@K, tr(P).round()


@torch.no_grad()
def setup_space(pilot, seed, t):
    labels = list(pilot.model.adapters)
    a = torch.stack([v.A.detach().cpu().double() for v in pilot.model.adapters.values()])
    raw = torch.stack([pilot.s["history"].raw[k].cpu().double() for k in labels])
    C = a@raw@a.mT
    G = a@a.mT
    assert (G - torch.eye(32, dtype=G.dtype)).abs().max() < 2e-5
    P, X, report = normalized(C, labels, seed, t)
    def pack(tensor):
        return tensor.repeat_interleave(2, 0).to(pilot.device)
    pilot.hist = pack(C)
    pilot.geom = {tag: tuple(map(pack, geometry(G, mat))) for tag, mat in (("H", P), ("X", X))}
    return report


def projected(d, flat, rho, ranks, G, geom):
    """Solve min ||(Y-d)A|| subject to isometry on P, zero cross term and fixed step."""
    P, GK, k = geom
    r = d.size(-1)
    protected = flat@P
    alpha_sq = (inner(flat, flat)/r).clamp_min(1e-280)
    T = d@GK
    T = T - protected@mul(1/alpha_sq, protected.mT@T)
    norm_t = weight_norm(T, G)
    budget = (rho.square() - weight_norm(protected, G).square()).clamp_min(0).sqrt()
    ok = (ranks == r) & (k > 0) & (k < r) & (rho > 0) & (norm_t > 1e-12*rho)
    alt = protected + mul(torch.where(ok, budget/norm_t.clamp_min(1e-280), 0.), T)
    return torch.where(ok[:, None, None], alt, flat), ok


def uniform(d, flat, partial, rho, G, ok):
    n2 = rho.square().clamp_min(1e-280)
    dot = flat@G
    cos_d = inner(dot, d)/n2
    cos_h = (inner(dot, partial)/n2).clamp(-1, 1)
    perp = d - mul(cos_d, flat)
    norm = weight_norm(perp, G)
    take = ok & (norm > 1e-10*rho)
    alt = mul(cos_h, flat) + mul(rho*(1-cos_h.square()).clamp_min(0).sqrt()/norm.clamp_min(1e-280), perp)
    return torch.where(take[:, None, None], alt, flat), take, cos_h, cos_d


def compare(d, flat, rho, ranks, G, geom, mode):
    if mode in ("E", "D"):
        return (flat if mode == "E" else d), (ranks == d.size(-1)), torch.zeros_like(rho), torch.zeros_like(rho)
    partial, ok = projected(d, flat, rho, ranks, G, geom)
    if mode == "U":
        step, good, cos_h, cos_d = uniform(d, flat, partial, rho, G, ok)
        deviation = (inner(step@G, flat)/rho.square().clamp_min(1e-280) - cos_h).abs()
        return step, good, deviation*good, (cos_h+1e-10 < cos_d) & good
    assert mode in ("H", "X")
    return partial, ok, torch.zeros_like(rho), torch.zeros_like(rho)


class Step(EqualStep):
    def __init__(self, params, p):
        super().__init__(params, p)
        self.mode = p.mode
        self.geom = p.geom["X" if self.mode == "X" else "H"]
        self.history = p.hist
        self.records = []
        p.logs.append((p.s["next_client"], self.mode, self.records))

    @torch.no_grad()
    def step(self, lr):
        before = torch.stack(self.params).double()
        AdamAdapter.step(self, lr)
        d = torch.stack(self.params).double() - before
        G = self.gram
        flat, rho, ranks = flatten_step(d, G)
        value, ok, deviation, beyond = compare(d, flat, rho, ranks, G, self.geom, self.mode)
        after = (before + value).float()
        delta = after.double() - before
        realized = weight_norm(delta, G)
        error = (realized-rho).abs()
        tol = 2e-6*rho + 4*torch.finfo(torch.float32).eps*(before.norm(dim=(1, 2))+rho)
        if not (error <= tol).all() or not torch.isfinite(after).all():
            raise ArithmeticError("written FP32 norm or finiteness")
        torch._foreach_copy_(self.params, list(after.unbind()))

        P = self.geom[0]
        high = value@P
        protection = (high-flat@P).norm(dim=(1, 2))/rho.clamp_min(1e-280)
        cross = (high.mT@(value-high)).norm(dim=(1, 2))/rho.square().clamp_min(1e-280)
        if self.mode in ("H", "X"):
            if not ((protection <= 2e-7) & ((cross <= 2e-7) | ~ok)).all():
                raise ArithmeticError("protected subspace or orthogonality invariant")
        if self.mode == "U" and not (deviation <= 2e-7).all():
            raise ArithmeticError("angular control")
        exists = rho > 0
        def angle(ref):
            cos = inner(delta@G, ref)/(rho*realized).clamp_min(1e-280)
            return torch.where(exists, torch.rad2deg(torch.acos(cos.clamp(-1, 1))), 0.)
        def energy(x, metric):
            return inner(x@metric, x)
        native_change = (delta-flat)@self.geom[0]
        values = torch.stack((exists, (ranks < d.size(-1)) & exists, ~ok, rho, realized, error,
                              angle(flat), angle(d), protection, cross, deviation, beyond,
                              energy(delta, self.history), energy(flat, self.history),
                              energy(delta-d, G), energy(flat-d, G), energy(native_change, G),
                              energy(delta-flat-native_change, G)), -1)
        self.records.append(values)


def measurements(p, records):
    rows = []
    assert len(p.logs) == len(records) == 10
    for i, ((slot, label, chunks), row) in enumerate(zip(p.logs, records, strict=True)):
        assert i == slot and label == p.mode and len(chunks) == row["steps"]
        z = torch.stack(chunks).cpu()
        assert torch.isfinite(z).all() and z.shape == (row["steps"], 24, len(CHANNELS))
        for j in range(24):
            out = dict(slot=slot, layer=j//2, projection="QV"[j%2], steps=int(row["steps"]))
            for idx, name in enumerate(CHANNELS):
                values = z[:, j, idx]
                reduce = torch.max if name in ("norm_error", "projection_residual", "cross_residual",
                                               "uniform_cosine_error") else torch.sum
                out[name] = float(reduce(values))
            rows.append(out)
    return rows
