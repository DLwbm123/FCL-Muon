"""Norm-matched spectral balancing of each server LoRA-B update."""

from statistics import mean

import torch


def effective_rank(matrix):
    singular = torch.linalg.svdvals(matrix.double())
    keep = singular > 1e-6 * singular.max()
    if not keep.any():
        return 0.0
    probabilities = singular[keep] / singular[keep].sum()
    return float((-probabilities * probabilities.log()).sum().exp())


@torch.no_grad()
def balanced_update(current, fedavg, p, beta=0.0, previous=None, *, step_scale=1.0):
    delta = fedavg.double() - current.double()
    if p == 1.0 and beta == 0.0:
        if step_scale == 1.0:
            return fedavg, None, delta
        step = delta * step_scale
        return (current.double() + step).to(current.dtype), None, step
    moment = delta if previous is None or beta == 0.0 else beta * previous + delta
    norm = delta.norm()
    if norm == 0:
        return fedavg, moment if beta else None, delta
    u, singular, vh = torch.linalg.svd(moment, full_matrices=False)
    keep = singular > 1e-12 * singular.max()
    if not keep.any():
        return fedavg, moment if beta else None, delta
    direction = (u[:, keep] * singular[keep].pow(p)) @ vh[keep]
    step = direction * (norm * step_scale / direction.norm())
    if not torch.isfinite(step).all():
        raise ArithmeticError("Nonfinite server SSB step")
    return (current.double() + step).to(current.dtype), moment if beta else None, step


def apply(pilot, parameters, last_round):
    state = pilot.s
    config = pilot.cfg["server_ssb"]
    proposals = state["agg_B"]
    round_starts = [b.detach().cpu() for b in parameters]
    if state["round"] == 0:
        state["ssb_momentum"] = [None] * len(proposals)
    diagnostics = []
    for layer, (start, fedavg, previous) in enumerate(
        zip(round_starts, proposals, state["ssb_momentum"], strict=True)
    ):
        updated, moment, step = balanced_update(start, fedavg, config["p"], config["beta"], previous,
                                               step_scale=config.get("step_scale", 1.0))
        proposals[layer] = updated
        state["ssb_momentum"][layer] = moment
        raw = fedavg.double() - start.double()
        deployed = updated.double() - start.double()
        raw_norm = float(raw.norm())
        diagnostics.append(dict(
            layer=layer,
            rank=start.shape[1],
            fedavg_effective_rank=effective_rank(raw),
            step_effective_rank=effective_rank(step),
            fedavg_step_norm=raw_norm,
            intended_step_norm=float(step.norm()),
            deployed_step_norm=float(deployed.norm()),
            cumulative_effective_rank=effective_rank(updated) if last_round else None,
        ))
    record = dict(task=state["task"] + 1, round=state["round"] + 1, layers=diagnostics)
    if last_round:
        record["mean_cumulative_effective_rank"] = mean(row["cumulative_effective_rank"] for row in diagnostics)
        state.pop("ssb_momentum")
    state.setdefault("ssb_diagnostics", []).append(record)
