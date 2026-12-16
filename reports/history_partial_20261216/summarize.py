"""Combine measured branches and apply the locked development gate, with exact hit ratios."""
import csv
import itertools
import math
import os
from fractions import Fraction as F
from pathlib import Path
from statistics import mean


BASE = Path(__file__).resolve().parent
ARMS = ("E", "D", "H", "U", "X")
SEEDS = (0, 2)
POINTS = list(itertools.product(SEEDS, (3, 6, 8)))


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def write(file, rows):
    with (BASE/file).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: float(v) if isinstance(v, F) else v for k, v in row.items()})


def collect(src):
    for kind, stem in (("end", "CHECKS"), ("restore", "RESTORE"), ("space", "SPACE"),
                       ("scores", "PER_STAGE"), ("val", "CLIENTS"), ("steps", "STEPS")):
        if kind in ("end", "restore"):
            files = [f"{kind}_{s}.csv" for s in SEEDS]
        elif kind == "steps":
            files = [f"steps_{s}_{t}_{a}.csv" for s, t in POINTS for a in ARMS]
        else:
            files = [f"{kind}_{s}_{t}.csv" for s, t in POINTS]
        write(stem + ".csv", [r for f in files for r in read(src/f)])


def index(file, keys):
    rows = {}
    for r in read(BASE/file):
        key = tuple(int(r[k]) if k not in ("arm", "projection") else r[k] for k in keys.split())
        if key in rows:
            raise ValueError((file, key))
        rows[key] = r
    return rows


def rates(r):
    v = {"all_seen": F(100*int(r["hits"]), int(r["samples"]))}
    for split in ("val", "old", "new"):
        n = int(r[split+"_n"])
        for name in ("hits", "within", "stolen", "cross"):
            v[split+"_"+name] = F(100*int(r[split+"_"+name]), n)
        assert v[split+"_within"] - v[split+"_stolen"] == v[split+"_hits"]
        assert 0 <= v[split+"_stolen"] <= v[split+"_cross"] <= 100 - v[split+"_hits"]
    return v


def verify_steps():
    checks = index("CHECKS.csv", "seed")
    assert set(checks) == {(s,) for s in SEEDS}
    for r in checks.values():
        assert max(float(r[k]) for k in ("qkv_max_abs", "history_rel", "center_max_abs", "scatter_rel")) <= 1e-5
    links = index("RESTORE.csv", "seed stage")
    assert set(links) == set(itertools.product(SEEDS, range(2, 11)))
    assert max(max(float(r["max_abs_reference"]), float(r["max_projector"])) for r in links.values()) <= 1e-5
    spaces = index("SPACE.csv", "seed stage layer")
    assert set(spaces) == {(s,t,j) for s,t in POINTS for j in range(12)}
    rows = index("STEPS.csv", "seed stage arm slot layer projection")
    assert len(rows) == len(POINTS)*len(ARMS)*10*24
    out = []
    for a in ARMS:
        subset = []
        for s, t in POINTS:
            for slot, j, q in itertools.product(range(10), range(12), ("Q", "V")):
                key = s,t,a,slot,j,q
                r = rows[key]
                e = rows[s,t,"E",slot,j,q]
                assert all(r[k] == e[k] for k in ("support", "steps", "val"))
                assert int(r["steps"]) == 5*math.ceil(int(r["support"])/16)
                assert all(math.isfinite(float(v)) for k,v in r.items() if k not in ("arm","projection"))
                subset.append(r)
        def total(k):
            return math.fsum(float(r[k]) for r in subset)
        def maximum(k):
            return max(float(r[k]) for r in subset)
        count = int(total("steps"))
        nz = int(total("nonzero"))
        if a in ("H", "X"):
            assert maximum("projection_residual") <= 2e-7
            assert total("proposal_dist2") <= total("equal_dist2")*(1+1e-5)
        if a == "U":
            assert maximum("uniform_cosine_error") <= 2e-7
        out.append(dict(arm=a, optimizer_steps=count//24, blocks=count, nonzero=nz,
                        deficient=int(total("rank_loss")), fallback=int(total("fallback")),
                        max_norm_error=maximum("norm_error"), max_protected_error=maximum("projection_residual"),
                        max_cross_error=maximum("cross_residual"), max_U_error=maximum("uniform_cosine_error"),
                        beyond=int(total("beyond_D")), angle_E=total("angle_from_E")/nz,
                        angle_D=total("angle_to_D")/nz, old_energy_relative=total("old_energy")/total("old_energy_E"),
                        proposal_error_relative=total("proposal_dist2")/total("equal_dist2")))
    write("NUMERICS.csv", out)


def analyze():
    verify_steps()
    st = index("PER_STAGE.csv", "seed stage arm")
    client = index("CLIENTS.csv", "seed stage arm slot")
    assert set(st) == {(s,t,a) for s,t in POINTS for a in ARMS} and len(client) == 10*len(st)
    for (s,t,a), row in st.items():
        ref = st[s,t,"E"]
        assert int(row["hits"]) == int(row["old_hits"]) + int(row["new_hits"])
        assert int(row["samples"]) == int(row["old_n"]) + int(row["new_n"])
        assert all(row[f] == ref[f] for f in ("old_n", "new_n", "val_n", "support"))
        group = [client[s,t,a,k] for k in range(10)]
        assert sum(int(r["support"]) for r in group) == int(row["support"])
        for field in ("n", "hits", "within", "stolen", "cross", "won", "lost"):
            assert sum(int(r[field]) for r in group) == int(row["val_"+field])
        for pop in ("val", "old", "new"):
            assert int(row[pop+"_hits"]) - int(ref[pop+"_hits"]) == int(row[pop+"_won"]) - int(row[pop+"_lost"])
    vals = {k: rates(r) for k, r in st.items()}
    av = []
    for seed in (*SEEDS, "all"):
        for a in ARMS:
            keys = [k for k in st if (seed == "all" or seed == k[0]) and a == k[2]]
            av.append(dict(seed=seed, arm=a, **{m: mean(vals[k][m] for k in keys) for m in vals[keys[0]]}))
    write("MEANS.csv", av)
    paired, summary = [], []
    for ref in ("E", "U", "X", "D"):
        sub = []
        for s, t in POINTS:
            h, b = (s,t,"H"), (s,t,ref)
            diff = {k:vals[h][k]-vals[b][k] for k in vals[h]}
            dt = {"net_"+f: int(st[h][f])-int(st[b][f]) for f in ("val_hits", "old_hits", "new_hits", "hits")}
            sub.append(dict(seed=s, stage=t, reference=ref, **diff, **dt))
        paired.extend(sub)
        for seed in (*SEEDS, "all"):
            grp = [r for r in sub if seed == "all" or r["seed"] == seed]
            row = dict(seed=seed, reference=ref, points=len(grp),
                       **{k:mean(r[k] for r in grp) for k in diff},
                       **{k:sum(r[k] for r in grp) for k in dt})
            row.update(val_wins=sum(r["val_hits"]>0 for r in grp), val_ties=sum(r["val_hits"]==0 for r in grp))
            summary.append(row)
    write("PAIRS.csv", paired)
    write("SUMMARY.csv", summary)
    overall = {r["reference"]:r for r in summary if r["seed"]=="all"}
    def wins(a):
        return sum(r["val_hits"] > 0 for r in summary if r["reference"] == a and r["seed"] != "all")
    main = overall["E"]
    passed = {
        "val_min": main["val_hits"] >= F(1,5),
        "val_net": main["net_val_hits"] > 0,
        "val_seeds": wins("E") >= 2,
        "uniform": overall["U"]["val_hits"] > 0 and wins("U") >= 2,
        "random": overall["X"]["val_hits"] > 0 and wins("X") >= 2,
        "old_floor": main["old_hits"] >= -F(1,10),
        "old_within_floor": main["old_within"] >= -F(1,10),
        "all_seen_floor": main["all_seen"] >= 0,
    }
    out = {k: int(v) for k,v in passed.items()}
    out["decision"] = "GO" if all(passed.values()) else "STOP"
    write("GATE.csv", [out])
    print(out)


if __name__ == "__main__":
    if os.getenv("INPUT_DIR"):
        collect(Path(os.environ["INPUT_DIR"]))
    analyze()
