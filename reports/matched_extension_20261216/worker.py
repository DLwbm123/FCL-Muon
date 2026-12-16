"""Reuse the instrumented seed-2 pilot. All new training starts at the archived T1."""
import csv
import json
import math
import os
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import linear
from fcl.checkpoint import restore_rng
from research.adamw_t10.storage import write
from research.head_regmean.pilot import observe
from research.stat_ablation.oat_oracle import accuracy
from research.stat_ablation.runtime import build, setup
from reports.adamw_equal_spectrum_20261207 import run as original
from reports.plasticity_aggregation_20261208.run import ObservedPilot
from reports.client_ssb_t10_20261206.run import net_step

CONTROL = original.classify


def classify(z, y, w, b, cut):
    row = CONTROL(z, y, w, b, cut)
    scores = linear(z.cuda(), w.float().cuda(), b.float().cuda()).cpu()
    new = y >= cut
    row["new_within_hits"] = int((scores[new, cut:].argmax(1) + cut == y[new]).sum())
    return row


class Trial(ObservedPilot):
    def budget(self):
        super().budget()
        if time.time() > self.clock["deadline"] - 180:
            raise TimeoutError("exit margin")


def main():
    setup()
    original.selfcheck()
    lane = Path.cwd()
    seed, kind = divmod(int(lane.name), 2)
    src = Path(os.environ["STUDY_ROOT"])
    clock = json.loads((lane.parent / "clock.json").read_text())
    p = build(clock, pilot_class=Trial)
    p.arm, p.multiplier = [("half", .5), ("three_quarters", .75)][kind]
    expected = dict(seed=seed, dataset="seq-imagenetr", alpha=.05, clients=10,
                    tasks=10, rounds=5, epochs=5, batch=16, rank=32, lr=.0002)
    assert all(p.cfg[k] == v for k, v in expected.items())
    assert p.cfg["route"]["mode"] == "rrs" and seed in (0, 1)
    identity = dict(p.identity)
    p.out = lane
    os.environ["STUDY_ROOT"] = str(lane)
    p.identity["method"] = "match_repeat_" + p.arm
    with (lane.parent / "reference.csv").open() as f:
        ref = {int(r["stage"]): r for r in csv.DictReader(f)
               if r["basis"] == "rrs" and int(r["seed"]) == seed and r["arm"] == "adamw"}
    assert set(ref) == set(range(1, 11))
    if (lane / "latest.pt").exists():
        p.restore()
    else:
        cp = torch.load(src / "src/runs/rrs_shared/T1.pt", weights_only=False, map_location="cpu")
        assert cp["config"] == p.cfg and cp["identity"] == identity
        p.model.add_head(20)
        p.model.load_state_dict(cp["model"], strict=True)
        for name, adapter in p.model.adapters.items():
            adapter.merged = cp["merged_flags"][name]
            assert adapter.merged
        p.s = cp["state"]
        assert (p.s["task"], p.s["phase"], p.s["merges"]) == (1, "task_start", [0])
        restore_rng(cp["rng"])
        del cp
        counts = accuracy(torch.tensor(p.s["stages"][0]["branch_readouts"]["full"]["confusion"]), 20)
        counts.update(old_within_hits=0, old_to_new=0, new_to_old=0, new_within_hits=counts["hits"])
        p.s.update(weight_steps={}, oat_means=p.s["stat_branches"]["full"]["means"], scores={1: counts})
        p.save()
        p.restore()
    print("Anchor verified", seed, kind, flush=True)

    def record(t):
        row = p.s["scores"][t]
        assert row["hits"] == row["old_hits"] + row["new_hits"]
        assert all(row[k] == int(ref[t][k]) for k in ("samples", "old_n", "new_n"))
        assert row["old_hits"] <= row["old_within_hits"] <= row["old_n"]
        assert row["new_hits"] <= row["new_within_hits"] <= row["new_n"]
        extra = dict(steps=0, visits=0, task_net=None, factor_bytes=0, reload_ok=1)
        if t == 1:
            assert all(int(ref[t][k]) == v for k, v in row.items() if k != "new_within_hits")
        else:
            visits = [r for r in p.s["training_records"] if r["task"] == t - 1]
            groups = p.manifest["partitions"]["train"][t - 1]
            n, k = sum(r["visited"] for r in visits), sum(r["steps"] for r in visits)
            assert n == 25 * sum(map(len, groups))
            assert k == 25 * sum(math.ceil(len(g) / 16) for g in groups)
            assert len(list(lane.glob(f"round{t:02}_*.json"))) == 5
            factors = lane / f"factors_{t:02}.pt"
            extra.update(steps=k, visits=n, task_net=net_step(factors),
                         factor_bytes=factors.stat().st_size)
        write(lane, lane / f"stage{t:02}.json",
              dict(seed=seed, stage=t, arm=p.arm, **row, **extra))
        print("Stage", t, int(time.time()), flush=True)

    for prior in sorted(p.s["history"].committed):
        if not (lane / f"stage{prior+1:02}.json").exists():
            record(prior + 1)
    while p.s["phase"] != "complete":
        phase = p.s["phase"]
        t = p.s["task"] + 1
        if phase == "ready_evaluation":
            with observe(p.model), patch.object(original, "classify", classify):
                p.s["scores"][t] = p.score()
        p.step()
        if phase == "committed":
            p.restore()
            assert p.s["history"].committed == set(range(t))
            record(t)
    assert len(list(lane.glob("stage??.json"))) == 10
    print("Complete", torch.cuda.max_memory_reserved(), flush=True)


if __name__ == "__main__":
    main()
