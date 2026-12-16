"""Collect only bounded tabular data. Do not copy pixels, factors or checkpoints."""
import itertools
import json
import math
import os
from pathlib import Path

from summarize import ARMS, FIELDS, STAGES, ROOT, REPEAT, index, read, save, counts


def read_rounds():
    rows = read(ROOT / "PER_MATRIX.csv")
    groups = {}
    for r in rows:
        key = int(r["seed"]), r["arm"], int(r["stage"]), int(r["round"]), r["metric"]
        block = int(r["layer"]), r["projection"]
        entry = groups.setdefault(key, {})
        assert block not in entry
        values = [float(r[x]) for x in ("own", "cross", "net")]
        assert all(math.isfinite(v) for v in values)
        own, cross, net = values
        assert own >= 0 and net >= 0
        assert abs(own + cross - net) <= 1e-9*(1 + own + net)
        entry[block] = values
    keys = list(itertools.product((0, 1), ARMS[:2], STAGES, range(1, 6), ("history", "weight")))
    assert set(keys) == set(groups)
    per_round = []
    for k in keys:
        r = groups[k]
        assert set(r) == set(itertools.product(range(12), ("Q", "V")))
        own, cross, net = [math.fsum(a) for a in zip(*r.values())]
        assert own > 0 and abs(own + cross - net) <= 1e-9*(1 + own + net)
        per_round.append(dict(seed=k[0], arm=k[1], stage=k[2], round=k[3], metric=k[4],
                              own=own, cross=cross, net=net, cross_over_own=cross/own))
    save("PER_ROUND.csv", per_round)


def collect(src):
    rows = []
    matrices = []
    for lane in range(4):
        path = src / str(lane)
        seed, arm = lane // 2, ARMS[lane % 2]
        assert (src / f"done.{lane}").exists()
        for t in range(1, 11):
            r = json.loads((path / f"stage{t:02}.json").read_text())
            assert (r["stage"], r["seed"], r["arm"]) == (t, seed, arm)
            rows.append(r)
            if t == 1:
                continue
            for j in range(1, 6):
                for m in json.loads((path / f"round{t:02}_{j}.json").read_text()):
                    for metric in ("history", "weight"):
                        matrices.append(dict(seed=seed, arm=arm, stage=t, round=j,
                                             layer=m["layer"], projection=m["projection"],
                                             metric=metric, **m[metric]))
    save("TRAINING.csv", rows)
    save("PER_MATRIX.csv", matrices)


def verify():
    ref = index([r for r in read(REPEAT / "PER_STAGE.csv") if r["basis"] == "rrs"])
    data = index(read(ROOT / "TRAINING.csv"))
    assert set(data) == set(itertools.product(range(2), ARMS[:2], range(1, 11)))
    for (s, a, t), row in data.items():
        r = counts(row)
        assert int(row["reload_ok"]) == 1
        baseline = ref[s, "adamw", t]
        for k in (FIELDS[:-1] if t == 1 else ("samples", "new_n", "old_n")):
            assert int(baseline[k]) == r[k]
        if t > 1:
            eq = ref[s, "equal", t]
            assert int(row["factor_bytes"]) > 0 and float(row["task_net"]) > 0
            assert 0 < int(row["visits"]) <= int(row["steps"])*16
            assert all(row[k] == data[s, ARMS[0], t][k] for k in ("visits", "steps"))
            for comparison in (eq, baseline):
                if comparison["local_steps"]:
                    assert int(row["steps"]) == int(comparison["local_steps"])
    read_rounds()
    print("Verified 4 shared anchors and 36 continuation stages, 180 training rounds.")


if __name__ == "__main__":
    if os.environ.get("INPUT_DIR"):
        collect(Path(os.environ["INPUT_DIR"]))
    verify()
