"""Recompute paired effects from sibling reports. Standard library, no models or network."""
import csv
from itertools import product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
BASIS = "rrs_spectrum_replication_20261207"
REGRESSION = "rounds_20261214"
REPLAY = "sync_compatibility_20261215"
ROBUSTNESS = "late_pairs_20261212"


def read(folder, file="PER_STAGE.csv", **fixed):
    with (HERE.parent / folder / file).open(encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle)
                if all(row[k] == v for k, v in fixed.items())]


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.8f}" if isinstance(v, float) else v) for k, v in r.items()})


def arm(rows, label, seeds, stages):
    items = [((int(r["seed"]), int(r["stage"])), r) for r in rows if r["arm"] == label]
    index = dict(items)
    assert len(index) == len(items) and set(index) == set(product(seeds, stages)), label
    return index


def counts(r, part):
    key = "val" if part == "v" and "val_n" in r else part
    hits, size = int(r[key + "_hits"]), int(r[key + "_n"])
    assert 0 <= hits <= size
    return hits, size


def test(r):
    old, no = counts(r, "old")
    new, nn = counts(r, "new")
    assert old + new == int(r.get("hits", old + new))
    assert no + nn == int(r.get("samples", no + nn)) > 0
    return old, no, new, nn


def compare(x, y):
    ox, no, nx, nn = test(x)
    oy, ro, ny, rn = test(y)
    assert (no, nn) == (ro, rn) and min(no, nn) > 0
    n = no + nn
    return dict(candidate_pct=100*(ox+nx)/n, reference_pct=100*(oy+ny)/n,
                all_pp=100*(ox+nx-oy-ny)/n, old_pp=100*(ox-oy)/no, new_pp=100*(nx-ny)/nn,
                old_contribution_pp=100*(ox-oy)/n, new_contribution_pp=100*(nx-ny)/n)


def trajectories():
    # Use the original test counts. Separately check the archived replay and shared controls.
    base = read(BASIS)
    agg = read(REGRESSION)
    late = read(ROBUSTNESS)
    seeds = (0, 1, 2)
    stages = range(1, 11)
    for basis, label in product(("rrs", "pca"), ("adamw", "equal")):
        x = arm([r for r in base if r["basis"] == basis], label, seeds, stages)
        y = arm(read(REPLAY, dataset="ir", basis=basis, cell="actual"), label, seeds, stages)
        assert all(test(x[i]) == test(y[i]) for i in x)
        # The original seed table only includes old-only hits. Use the matched replay
        # for new-only hits after checking both groups' original all-candidate counts.
        for i, row in x.items():
            assert int(row["old_within_hits"]) == int(y[i]["old_within_hits"])
            row["new_within_hits"] = y[i]["new_within_hits"]
        if (basis, label) == ("rrs", "equal"):
            z = arm(agg, "F", seeds, stages)
            assert all(test(x[i]) == test(z[i]) for i in x)
    pairs = [
        (BASIS, "rrs", [r for r in base if r["basis"] == "rrs"], "equal", "adamw", seeds),
        (BASIS, "pca", [r for r in base if r["basis"] == "pca"], "equal", "adamw", seeds),
        (REGRESSION, "rrs", agg, "W", "F", seeds),
    ]
    for cond in ("alpha", "partial", "order", "cifar"):
        pairs.append((ROBUSTNESS, cond, [r for r in late if r["condition"] == cond],
                      "equal", "adamw", (1,) if cond == "cifar" else (2,)))
    summary, curves = [], []
    for src, cond, raw, a, b, ss in pairs:
        x, y = (arm(raw, name, ss, stages) for name in (a, b))
        assert all(test(x[s, 1]) == test(y[s, 1]) for s in ss)
        delta = {(s, t): compare(x[s, t], y[s, t]) for s, t in x if t > 1}
        if src in (BASIS, REGRESSION):
            for i, d in delta.items():
                for group in ("old", "new"):
                    key = group + "_within_hits"
                    for r in (x[i], y[i]):
                        hits, size = counts(r, group)
                        assert hits <= int(r[key]) <= size
                    gain = 100*(int(x[i][key])-int(y[i][key])) / int(x[i][group+"_n"])
                    d[group+"_within_pp"] = gain
                    d[group+"_stolen_pp"] = gain - d[group+"_pp"]
        meta = dict(source=src, condition=cond, candidate=a, reference=b)
        for (s, t), item in sorted(delta.items()):
            curves.append(dict(**meta, seed=s, stage=t, **item))
        for tag, ids in [(str(s), [s]) for s in ss] + ([("mean", ss)] if len(ss) > 1 else []):
            for lo, hi in ((2, 4), (5, 10), (2, 10), (10, 10)):
                block = [delta[s, t] for s in ids for t in range(lo, hi+1)]
                d = {k: mean(r[k] for r in block) for k in block[0]}
                assert abs(d["all_pp"] - d["old_contribution_pp"] - d["new_contribution_pp"]) < 1e-10
                summary.append(dict(**meta, seed=tag, first=lo, last=hi, **d))
    write("CONTINUOUS.csv", summary)
    write("STAGES.csv", curves)


def forks():
    earlier = ((0, 1), (2, 5, 10))
    local = ((0, 1, 2), (4, 7, 9))
    partial = ((0, 2), (3, 6, 8))
    plans = [
        ("mgsa_20261213", "BY_POINT", earlier, "W-F mgsa-F"),
        ("response_budget_20261214", "BY_POINT", earlier, "D-F D-H"),
        ("shared_update_20261215", "POINTS", earlier, "J-F J-R"),
        ("bounded_update_20261215", "POINTS", earlier, "D-F"),
        ("output_envelope_20261215", "POINTS", earlier, "C-F C-D"),
        ("center_feedback_20261215", "POINTS", earlier, "H-F H-L H-Z"),
        ("input_equal_20261216", "PER_STAGE", local, "W-E W-P W-X"),
        ("joint_rrs_20261216", "PER_STAGE", local, "R-E J-E J-W J-G J-K J-R"),
        ("history_partial_20261216", "PER_STAGE", partial, "H-E H-U H-X H-D U-E U-D D-E X-E"),
    ]
    results = []
    for src, table, (seeds, stages), pairs in plans:
        data = read(src, table + ".csv")
        data = [r for r in data if r.get("head", "rebuilt") == "rebuilt"]
        for contrast in pairs.split():
            a, b = contrast.split("-")
            x, y = (arm(data, label, seeds, stages) for label in (a, b))
            row = dict(source=src, table=table, candidate=a, reference=b,
                       seeds="/".join(map(str, seeds)), stages="/".join(map(str, stages)), points=len(x))
            for group in ("v", "old", "new"):
                pp, net, inside, total = [], 0, 0, 0
                if group != "v" and src == "center_feedback_20261215":
                    continue  # This exercise used no official test set.
                for i in x:
                    xc, n = counts(x[i], group)
                    yc, m = counts(y[i], group)
                    assert n == m and n > 0
                    prefix = "val" if group == "v" and "val_n" in x[i] else group
                    for r, correct in ((x[i], xc), (y[i], yc)):
                        assert int(r[prefix+"_within"]) - int(r[prefix+"_stolen"]) == correct
                    pp.append(100*(xc-yc)/n)
                    net += xc-yc
                    total += n
                    inside += int(x[i][prefix+"_within"]) - int(y[i][prefix+"_within"])
                row.update({group+"_pp": mean(pp), group+"_n": total, group+"_net": net,
                            group+"_within_net": inside, group+"_stolen_net": inside-net})
            if "old_pp" in row:
                row["all_pp"] = mean(compare(x[i], y[i])["all_pp"] for i in x)
                row["all_net"] = row["old_net"] + row["new_net"]
            results.append(row)
    write("FIRST_ROUND.csv", results)


if __name__ == "__main__":
    trajectories()
    forks()
