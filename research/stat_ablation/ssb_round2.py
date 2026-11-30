"""One-matrix server steps and diagnostics for the frozen second SSB study."""

from statistics import mean

import torch

from .ssb import effective_rank


MODES = ("fedavg", "ssb_fro", "fedavg_shrink", "ssb_top", "fedavg_top_norm",
         "ssb_consensus", "ssb_consensus_top")


def spearman(x, y):
    def ranks(z):
        _, inv, counts = torch.unique(z, sorted=True, return_inverse=True, return_counts=True)
        return (counts.cumsum(0) - (counts + 1) / 2)[inv].double()

    u, v = ranks(x), ranks(y)
    u, v = u - u.mean(), v - v.mean()
    denom = u.norm() * v.norm()
    return float(u.dot(v) / denom) if denom else None


@torch.no_grad()
def server_step(deltas, sizes, mode):
    if mode not in MODES or len(sizes) != len(deltas) or not sizes or min(sizes) <= 0:
        raise ValueError("Invalid server aggregation input")
    clients = torch.stack(deltas).double()
    weights = clients.new_tensor(sizes) / sum(sizes)
    g = (clients * weights[:, None, None]).sum(0)
    u, s, vh = torch.linalg.svd(g, full_matrices=False)
    keep = s > 1e-12 * s[0]
    u, s, vh = u[:, keep], s[keep], vh[keep]
    q = s.numel()
    fro = float(g.norm())
    if not q:
        return g, dict(q=0, sigma1_G=0., fro_G=0., head_ratio=None, sigma1_step=0., fro_step=0.,
                       erank_G_over_r=0., erank_step_over_r=0., a_min=None, a_q25=None,
                       a_med=None, a_q75=None, a_tail_med=None, spearman_a_sigma=None,
                       gain_over_sigma_med=None, gain_over_sigma_tail_med=None)

    sig = s[0]
    head = fro / (q**0.5 * sig)
    projections = torch.einsum("ni,knr,ir->ki", u, clients, vh)
    projected_sum = weights @ projections
    if not torch.allclose(projected_sum, s, rtol=1e-7, atol=1e-12 * float(sig)):
        raise ArithmeticError("Consensus projection differs from the aggregate singular values")
    a = (s / (weights @ projections.abs()).clamp_min(1e-300)).clamp(0, 1)

    if mode == "fedavg":
        step, gain = g, s
    elif mode == "fedavg_shrink":
        step, gain = head*g, head*s
    elif mode == "fedavg_top_norm":
        step, gain = g/head, s/head
    else:
        if mode == "ssb_fro":
            gain = torch.ones_like(s) * (fro / q**0.5)
        elif mode == "ssb_top":
            gain = sig.expand_as(s)
        elif mode == "ssb_consensus":
            gain = a * (fro / a.norm())
        else:
            gain = sig * a
        step = (u * gain) @ vh
    if not torch.isfinite(step).all():
        raise ArithmeticError("Nonfinite server step")
    ratio = gain / s
    tail = q // 2
    log = dict(q=q, sigma1_G=float(sig), fro_G=fro, head_ratio=float(head),
               sigma1_step=float(gain.max()), fro_step=float(step.norm()),
               erank_G_over_r=effective_rank(g)/g.shape[1],
               erank_step_over_r=effective_rank(step)/g.shape[1],
               a_min=float(a.min()), a_q25=float(a.quantile(.25)), a_med=float(a.median()),
               a_q75=float(a.quantile(.75)), a_tail_med=float(a[tail:].median()),
               spearman_a_sigma=spearman(a, s) if q > 2 else None,
               gain_over_sigma_med=float(ratio.median()),
               gain_over_sigma_tail_med=float(ratio[tail:].median()) if q > 1 else None)
    return step, log


def apply(pilot, parameters, last_round):
    state = pilot.s
    mode = pilot.cfg["server_round2"]["mode"]
    endpoints = state.pop("round2_client_B")
    start = [b.detach().cpu().double() for b in parameters]
    layers = []
    for layer, (base, client_ends) in enumerate(zip(start, zip(*endpoints, strict=True), strict=True)):
        step, log = server_step([end.double() - base for end in client_ends], state["sizes"], mode)
        if mode != "fedavg":
            state["agg_B"][layer] = (base + step).to(state["agg_B"][layer].dtype)
        deployed = state["agg_B"][layer].double() - base
        layers.append(dict(layer=layer, rank=base.shape[1], mode=mode, **log,
                           deployed_step_norm=float(deployed.norm()),
                           cumulative_effective_rank=effective_rank(state["agg_B"][layer]) if last_round else None))
    record = dict(task=state["task"]+1, round=state["round"]+1, layers=layers)
    if last_round:
        record["mean_cumulative_effective_rank"] = mean(row["cumulative_effective_rank"] for row in layers)
    state.setdefault("ssb_diagnostics", []).append(record)
