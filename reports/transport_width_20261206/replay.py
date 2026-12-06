"""Run one cached trajectory. CACHE points to its V0 directory, OUT to a new JSON."""
import json
import math
import os
from pathlib import Path
from statistics import mean

import torch
from research.stat_ablation.oat import lda, mahalanobis_min, select_bandwidth
from research.stat_ablation.oat_oracle import accuracy, test_matrix
from research.stat_ablation.statistics import merge, projection


def nested_basis():
    base = projection(768, 64)
    gaussian = projection(768, 64, seed=530912)
    extra = torch.linalg.qr(gaussian - base @ (base.T @ gaussian)).Q
    wide = torch.cat((base, extra), dim=1)
    assert torch.equal(wide[:, :64], base)
    assert (wide.T @ wide - torch.eye(128)).abs().max() < 1e-12
    return wide


def choose_weights(pairs, reference):
    model = lda(reference["means"], reference["scatter"], reference["counts"].sum())
    distances = [mahalanobis_min(x, *model) for x, _ in pairs]
    weights = {}
    effective = {}
    for band in (math.inf, 768., 192., 48., 12.):
        values = [torch.ones_like(d) if math.isinf(band)
                  else ((768 - d) / (2 * band)).clamp(-700, 700).exp() for d in distances]
        w = torch.cat(values)
        effective[band] = (None, None, float(w.sum() ** 2 / w.square().sum()))
        weights[band] = values
    selected = select_bandwidth(effective, 64)
    return weights[selected], selected, effective[selected][2]


def fit(pairs, basis, weights=None):
    packets = []
    for idx, (x, delta) in enumerate(pairs):
        h = x @ basis
        w = torch.ones(len(h), dtype=h.dtype) if weights is None else weights[idx]
        n = w.sum()
        hm, dm = (w @ h) / n, (w @ delta) / n
        hc, dc = h - hm, delta - dm
        hh, dh = hc.T @ (w[:, None] * hc), dc.T @ (w[:, None] * hc)
        if weights is None:
            hm, dm, hh, dh = [v.float().double() for v in (hm, dm, hh, dh)]
        packets.append((n, hm, dm, hh, dh))
    total = sum(p[0] for p in packets)
    hm = sum(n * h for n, h, *_ in packets) / total
    dm = sum(n * d for n, _, d, *_ in packets) / total
    hh = sum(c + n * torch.outer(h - hm, h - hm) for n, h, _, c, _ in packets)
    dh = sum(c + n * torch.outer(d - dm, h - hm) for n, h, d, _, c in packets)
    reg = float(.1 * hh[:64, :64].trace() / (total * 64) + 1e-6)
    maps = {}
    for width in (64, 128):
        cov = hh[:width, :width] + (total * reg) * torch.eye(width, dtype=hh.dtype)
        u = torch.linalg.solve(cov, dh[:, :width].T).T
        maps[width] = (torch.eye(basis.shape[0], dtype=u.dtype) + u @ basis[:, :width].T,
                       dm - u @ hm[:width])
    return maps, reg


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    root = Path(os.environ["CACHE"])
    receipt = json.loads((root / "V0.json").read_text())
    assert receipt["mode"] == "A0" and receipt["tasks"] == 10 and receipt["status"] == "completed"
    basis = nested_basis()
    states = {}
    history = {}
    reference = previous_truth = None
    rows = []
    for task in range(1, 11):
        data = torch.load(root / f"cache{task:02d}.pt", mmap=True, weights_only=True, map_location="cpu")
        prev = reference
        reference, w_full, b_full, meta, archived_map = merge(
            data["packets"], prev, basis[:, :64].contiguous(), mode="full", return_map=True)
        truth = data["truth"]
        if task > 1:
            pairs = []
            for (x, y), (z, labels) in zip(data["older"], data["groups"][-1], strict=True):
                assert torch.equal(y, labels)
                pairs.append((x.double(), z.double() - x.double()))
            weights, band, ess = choose_weights(pairs, prev)
            equal, eqreg = fit(pairs, basis)
            delta = max(float((a-b).abs().max()) for a,b in zip(equal[64], archived_map))
            assert delta < 2e-6 and abs(eqreg - meta["ridge_u"]) < 1e-10, (delta, eqreg, meta)
            equal[64] = archived_map
            weighted, wreg = (equal, eqreg) if math.isinf(band) else fit(pairs, basis, weights)
            precision, _, _ = lda(truth["means"], truth["scatter"], truth["counts"].sum())
        for weighting in ("equal", "oat"):
            for width in (64, 128):
                arm = f"{weighting}{width}"
                md = eu = reg = None
                if task == 1:
                    means = reference["means"]
                else:
                    transform, offset = (equal if weighting == "equal" else weighted)[width]
                    reg = eqreg if weighting == "equal" else wreg
                    means = torch.cat((states[arm] @ transform.T + offset, reference["means"][-20:]))
                    error = previous_truth @ transform.T + offset - truth["means"][:-20]
                    md = float(((error @ precision * error).sum(1).clamp_min(0)).sqrt().mean())
                    eu = float(error.norm(dim=1).mean())
                states[arm] = means
                if arm == "equal64":
                    assert torch.equal(means, reference["means"])
                    w, b = w_full, b_full
                else:
                    _, w, b = lda(means, reference["scatter"], reference["counts"].sum())
                counts = accuracy(test_matrix(*data["test"], w, b), 20)
                if task == 1 or arm == "equal64":
                    assert counts == receipt["stages"][task-1]["readouts"]["full"], counts
                acc = 100 * counts["hits"] / counts["samples"]
                history.setdefault(arm, []).append(acc)
                rows.append(dict(seed=receipt["seed"],task=task,arm=arm,mahalanobis=md,euclidean=eu,
                    all_pct=acc,aia_pct=mean(history[arm]),old_pct=100*counts["old_hits"]/counts["old_n"]
                    if counts["old_n"] else None,new_pct=100*counts["new_hits"]/counts["new_n"],
                    old_classes=(task-1)*20,ridge=reg,h2=band if task>1 and weighting=="oat" and math.isfinite(band) else None,
                    ess=ess if task>1 and weighting=="oat" else None,**counts))
        previous_truth = truth["means"].clone()
        print("Completed stage", task, flush=True)
    Path(os.environ["OUT"]).write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
