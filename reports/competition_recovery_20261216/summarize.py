"""Regenerate all published tables using only aggregate CSV inputs. No private data needed."""
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
import sys

BASE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
STAGES = tuple(range(2, 11))
CELLS = ("actual", "center")
ARMS = ("adamw", "equal")
WINDOWS = {"T5-T9": range(5, 10), "T10": [10], "T2-T4": range(2, 5), "T2-T10": STAGES}
POINTS = ("low", "high", "equal_native", "adamw_native", "common4")
REGIONS = ("high_retention", "strict", "full")
KEY = ("seed", "stage", "arm", "cell")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (BASE/name).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ident(row):
    return (int(row["seed"]), int(row["stage"]), row["arm"], row["cell"])


def raw_points(folder):
    """Collect per-trajectory receipts once. No score gaps or sample identifiers."""
    checks, points, curves = [], [], []
    for i, (seed, arm) in enumerate(product(SEEDS, ARMS)):
        c = read(folder/f"check_{i}.csv")
        assert len(c) == 1 and (int(c[0]["seed"]), c[0]["arm"]) == (seed, arm)
        assert int(c[0]["stages"]) == 10 and int(c[0]["cells"]) == 18
        mode = "cache" if arm == "adamw" and seed < 2 else "factors"
        assert c[0]["source"] == mode
        if mode == "factors":
            assert float(c[0]["terminal_abs"]) == 0
        checks.extend(c)
        pt, cv = read(folder/f"points_{i}.csv"), read(folder/f"curve_{i}.csv")
        assert len(pt) == 18
        for data in (pt, cv):
            assert {ident(r) for r in data} == set(product([seed], STAGES, [arm], CELLS))
        points.extend(pt)
        curves.extend(cv)
    write("CHECKS.csv", checks)
    write("FRONTIER.csv", sorted(curves, key=lambda r: (*ident(r), int(r["old_first"]))))
    return points


def get_data(folder=None):
    raw = raw_points(folder) if folder else read(BASE/"PER_STAGE.csv")
    refs = {ident(r): r for r in read(BASE.parent/"sync_compatibility_20261215"/"PER_STAGE.csv")
            if r["dataset"] == "ir" and r["basis"] == "rrs" and r["cell"] in CELLS
            and r["arm"] in ARMS and int(r["stage"]) > 1}
    rows, front = {}, defaultdict(dict)
    for r in read(BASE/"FRONTIER.csv"):
        curve = front[ident(r)]
        q0, q1, value = (int(r[k]) for k in ("old_first", "old_last", "best_new"))
        assert 0 <= q0 <= q1
        for q in range(q0, q1+1):
            assert q not in curve
            curve[q] = value
    for p in raw:
        key = ident(p)
        assert key not in rows
        row = {k: p[k] for k in KEY}
        for k in ("old_n", "new_n", "zero_old", "zero_new", "protected_new", "recovered",
                  "eligible", "delta", "old_ceiling", "new_ceiling", "reachable", "holes",
                  "ties", "cross_ties", "zero_ties"):
            row[k] = float(p[k]) if k == "delta" else int(p[k])
        for a,b in (("old_n", "old_n"), ("new_n", "new_n"), ("old_ceiling", "old_within_hits"),
                    ("new_ceiling", "new_within_hits"), ("zero_old", "old_hits"), ("zero_new", "new_hits")):
            assert row[a] == int(refs[key][b]), (key, a)
        f = front[key]
        assert min(f) == 0 and max(f) == row["old_ceiling"] and f[0] == row["new_ceiling"]
        assert len(f) == row["reachable"] == max(f)+1-row["holes"]
        assert f[row["zero_old"]] == row["protected_new"]
        assert all(0 <= f[j] <= f[i] for i,j in zip(sorted(f),sorted(f)[1:]))
        gain, eligible, n, o = row["recovered"], row["eligible"], row["new_n"], row["old_n"]
        assert row["zero_new"] + gain == row["protected_new"]
        assert 0 <= gain <= eligible == row["new_ceiling"]-row["zero_new"]
        assert (row["delta"] > 0) == (gain > 0) and row["delta"] >= 0
        row.update(old_pct=100*row["zero_old"]/o, new_pct=100*row["zero_new"]/n,
                   protected_new_pct=100*row["protected_new"]/n, gain_pp=100*gain/n,
                   all_gain_pp=100*gain/(o+n), recovery_pct=100*gain/eligible if eligible else None)
        rows[key] = row
    assert len(raw) == len(rows) == 108 and set(rows) == set(refs) == set(front)
    assert set(rows) == set(product(SEEDS, STAGES, ARMS, CELLS))
    if folder:
        write("PER_STAGE.csv", [rows[k] for k in sorted(rows)])
    return rows, front


def feasibility(q, f):
    if q in f:
        return "ok"
    return "ceiling" if q > max(f) else "tie"


def compare_point(meta, name, q, e, d, fe, fd):
    n, o = e["new_n"], e["old_n"]
    out = dict(**meta, target=name, q=q, old_n=o, new_n=n, old_pct=100*q/o)
    for k, r, f in (("equal",e,fe), ("adamw",d,fd)):
        out.update({k+"_status":feasibility(q, f), k+"_ceiling_shortfall":max(0, q-max(f)),
                    k+"_old_delta":q-r["zero_old"], k+"_new":f.get(q),
                    k+"_pct":100*f[q]/n if q in f else None})
    ok = q in fe and q in fd
    out.update(valid=int(ok), new_net=fe[q]-fd[q] if ok else None,
               new_gap_pp=100*(fe[q]-fd[q])/n if ok else None)
    return out


def compare_region(meta, name, lower, fe, fd, n, o):
    upper = min(max(fe), max(fd))
    qs = [q for q in range(lower, upper+1) if q in fe and q in fd]
    diffs = [fe[q]-fd[q] for q in qs]
    size = len(qs)
    wins, ties = sum(v>0 for v in diffs), sum(v==0 for v in diffs)
    return dict(**meta, region=name, requested_low=lower, max_common_limit=upper,
                first=qs[0] if qs else None, last=qs[-1] if qs else None,
                n_targets=size, n_possible=max(0, upper-lower+1),
                old_n=o, new_n=n, wins=wins, ties=ties, losses=size-wins-ties,
                win_pct=100*wins/size if size else None, tie_pct=100*ties/size if size else None,
                loss_pct=100*(size-wins-ties)/size if size else None,
                mean_gap_pp=100*mean(diffs)/n if size else None,
                min_gap_pp=100*min(diffs)/n if size else None,
                max_gap_pp=100*max(diffs)/n if size else None)


def contrasts(rows, front):
    pairs, anchors, areas, sensitivity = [], [], [], []
    for s, t in product(SEEDS, STAGES):
        four = [rows[s,t,a,c] for a,c in product(ARMS, CELLS)]
        assert len({(r["old_n"], r["new_n"]) for r in four}) == 1
        common = min(r["zero_old"] for r in four)
        joint = {"seed": s, "stage": t, "q": common}
        for cell in CELLS:
            meta = dict(seed=s, stage=t, cell=cell)
            a, b = (s,t,"equal",cell), (s,t,"adamw",cell)
            e, d = rows[a], rows[b]
            fe, fd = front[a], front[b]
            n, o = e["new_n"], e["old_n"]
            low, high = sorted((e["zero_old"], d["zero_old"]))
            p = dict(**meta, old_n=o, new_n=n, q_low=low, q_high=high,
                     old_gap_pp=e["old_pct"]-d["old_pct"],
                     new_gap_pp=e["new_pct"]-d["new_pct"],
                     own_protected_new_gap_pp=e["protected_new_pct"]-d["protected_new_pct"],
                     recovery_gap_pp=e["gain_pp"]-d["gain_pp"])
            targets = (low, high, e["zero_old"], d["zero_old"], common)
            for label,q in zip(POINTS, targets):
                info = compare_point(meta, label, q, e, d, fe, fd)
                anchors.append(info)
                p[label+"_pp"] = info["new_gap_pp"]
                if label == "common4":
                    for k in ("equal_pct", "adamw_pct", "new_gap_pp"):
                        joint[cell+"_"+k] = info[k]
            for label,q in zip(REGIONS, (low, high, 0)):
                region = compare_region(meta, label, q, fe, fd, n, o)
                areas.append(region)
                p[label+"_region_pp"] = region["mean_gap_pp"]
            pairs.append(p)
        joint["valid"] = int(all(joint[c+"_new_gap_pp"] is not None for c in CELLS))
        for k in ("equal_pct", "adamw_pct", "new_gap_pp"):
            joint["center_minus_actual_"+k] = (joint["center_"+k]-joint["actual_"+k]
                                               if joint["valid"] else None)
        sensitivity.append(joint)
    return pairs, anchors, areas, sensitivity


def average(group, key):
    v = [r[key] for r in group if r[key] is not None]
    return mean(v) if v else None


def signed(group, key):
    v = [r[key] for r in group if r[key] is not None]
    return dict(covered=len(v), points=len(group),
                wins=sum(x > 1e-10 for x in v), ties=sum(abs(x) <= 1e-10 for x in v),
                losses=sum(x < -1e-10 for x in v))


def windows(records):
    for window, stages in WINDOWS.items():
        for seed in (*SEEDS, "all"):
            active = [r for r in records if int(r["stage"]) in stages and
                      (seed == "all" or int(r["seed"]) == seed)]
            yield dict(window=window, seed=seed), active


def summarize(rows, anchors, areas, sensitivity):
    rec, paired, bands, sens = [], [], [], []
    for tags, active in windows(list(rows.values())):
        for c,a in product(CELLS, ARMS):
            g = [r for r in active if r["cell"] == c and r["arm"] == a]
            gain = sum(i["recovered"] for i in g)
            eligible = sum(i["eligible"] for i in g)
            rec.append(dict(**tags, cell=c, arm=a, points=len(g),
                            improved=sum(i["recovered"] > 0 for i in g),
                            recovered=gain, eligible=eligible,
                            pooled_recovery_pct=100*gain/eligible if eligible else None,
                            **{k: average(g,k) for k in ("old_pct", "new_pct", "protected_new_pct",
                                                         "gain_pp", "all_gain_pp", "recovery_pct")}))
    for tags, active in windows(anchors):
        for c,k in product(CELLS, POINTS):
            g = [r for r in active if r["cell"] == c and r["target"] == k]
            ok = [r for r in g if r["valid"]]
            paired.append(dict(**tags, cell=c, target=k, **signed(g,"new_gap_pp"),
                               old_pct=average(ok,"old_pct"), equal_pct=average(ok,"equal_pct"),
                               adamw_pct=average(ok,"adamw_pct"), new_gap_pp=average(ok,"new_gap_pp"),
                               net=sum(r["new_net"] for r in ok) if ok else None,
                               equal_missing=sum(r["equal_status"] != "ok" for r in g),
                               adamw_missing=sum(r["adamw_status"] != "ok" for r in g)))
    for tags, active in windows(areas):
        for c,k in product(CELLS, REGIONS):
            g = [r for r in active if r["cell"] == c and r["region"] == k]
            bands.append(dict(**tags, cell=c, region=k, **signed(g,"mean_gap_pp"),
                              **{j:average(g,j) for j in ("mean_gap_pp", "win_pct", "tie_pct", "loss_pct")}))
    for tags, active in windows(sensitivity):
        ok = [r for r in active if r["valid"]]
        sens.append(dict(**tags, points=len(active), covered=len(ok),
                         **{j:average(ok,j) for j in active[0] if j.endswith(("_pp", "_pct"))}))
    write("RECOVERY.csv", rec)
    write("MATCHED.csv", paired)
    write("BANDS.csv", bands)
    write("SENSITIVITY.csv", sens)


def main(folder=None):
    rows, front = get_data(folder)
    pairs, anchors, areas, sens = contrasts(rows, front)
    write("PAIRED_STAGE.csv", pairs)
    write("TARGETS.csv", anchors)
    write("REGIONS.csv", areas)
    write("COMMON4.csv", sens)
    summarize(rows, anchors, areas, sens)
    print("Curves, paired stages, exact targets, regions:", len(front),len(pairs),len(anchors),len(areas))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
