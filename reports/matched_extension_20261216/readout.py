"""Use only the matching weights estimated on actual trajectories, without rematching."""
import itertools
import os
from pathlib import Path

from summarize import (ARMS, ROOT, SYNC, average, candidates, counts, delta, index,
                       rates, read, save, summarize)

CELLS = ("actual", "center", "scatter", "joint", "full")


def collect(src):
    for stem, output in [("counts", "REPLAY"), ("verified", "CHECKS"), ("old", "DRIFT")]:
        rows = [r for i in range(4) for r in read(src / f"{stem}_{i}.csv")]
        save(output + ".csv", rows)


def audit():
    checks = index(read(ROOT/"CHECKS.csv"), ("seed", "arm"))
    assert set(checks) == set(itertools.product(range(2), ARMS[:2]))
    for row in checks.values():
        assert int(row["stages_matched"]) == 10 and float(row["terminal_abs"]) == 0
        assert int(row["train_loaded"]) > 0 and int(row["test_loaded"]) > 0
    fresh = read(ROOT/"REPLAY.csv")
    assert len(fresh) == 200
    table = fresh + [r for r in read(SYNC/"PER_STAGE.csv")
                     if r["dataset"] == "ir" and r["basis"] == "rrs"]
    source = index(table, ("seed", "arm", "stage", "cell"))
    assert set(source) == set(itertools.product(range(3), ARMS, range(1, 11), CELLS))
    base = index(read(ROOT/"PER_STAGE.csv"))
    drift = index(read(ROOT/"DRIFT.csv"), ("seed", "arm", "stage", "mode"))
    assert set(drift) == set(itertools.product(range(2), ARMS[:2], range(2, 11), ("oat64", "equal_weight")))
    for k, row in source.items():
        d = counts(row)
        ref = counts(base[k[:3]])
        if k[3] == "actual":
            assert d == ref
        for side in ("old", "new"):
            assert d[side + "_n"] == ref[side + "_n"]
            assert d[side + "_hits"] - ref[side + "_hits"] == int(row[side + "_gain"]) - int(row[side + "_loss"])
    raw, matched, means = [], [], []
    for seed in range(3):
        for cell in CELLS:
            x = {k[:3]: rates(counts(v)) for k, v in source.items() if k[3] == cell and k[0] == seed}
            pts = {a: summarize(x, seed, a) for a in ARMS}
            raw.extend(dict(seed=seed, arm=a, cell=cell, **pts[a]) for a in ARMS)
            if cell == "actual":
                anchored = list(candidates(pts))
                choice = max(range(len(anchored)), key=lambda j: anchored[j][3]["old"], default=None)
            for j, (a, b, w, _) in enumerate(anchored):
                ref = {k: (1-w)*v + w*pts[b][k] for k, v in pts[a].items()}
                d = delta(pts["equal"], ref)
                if cell == "actual":
                    assert d["new"] == 0
                if seed == 2:
                    prev = next(r for r in read(SYNC/"STEP_MATCH.csv") if r["arm"] == "difference" and r["cell"] == cell)
                    assert all(abs(float(d[k]) - float(prev["aia2" if k == "all_seen" else k])) < 1e-10
                               for k in ("all_seen", "aia10", "old", "new", "new_within", "old_within"))
                matched.append(dict(seed=seed, cell=cell, left=a, right=b, right_weight=w,
                                    selected=int(j == choice), **d))
    for cell in CELLS:
        group = [r for r in matched if r["cell"] == cell and r["selected"]]
        ds = [{k: v for k, v in r.items() if k not in {"seed", "cell", "left", "right", "right_weight", "selected"}}
              for r in group]
        means.append(dict(cell=cell, seeds=len(ds), **average(ds)))
    save("READOUT.csv", raw)
    save("READOUT_MATCH.csv", matched)
    save("READOUT_MEAN.csv", means)
    for r in means:
        print(r["cell"], r["seeds"], *(round(float(r[k]), 4) for k in ("all_seen", "old", "new")))


if __name__ == "__main__":
    if os.environ.get("REPLAY_DIR"):
        collect(Path(os.environ["REPLAY_DIR"]))
    audit()
