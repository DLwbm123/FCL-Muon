"""Close an interrupted control without imputing stages or changing the original gate."""
import itertools
import json
import math
import os
from pathlib import Path
from statistics import mean

from summarize import (ROOT, ARMS, FIELDS, REPEAT, analyze, archive, counts,
                       index, read, save, rates, match, average)


def collect(src):
    stop = json.loads((src/"user_stop.json").read_text())
    training, factors = [], []
    for i in range(4):
        seed, arm = i//2, ARMS[i%2]
        lane = src/str(i)
        complete = 10 if seed == 0 else 5
        assert (src/f"done.{i}").is_file() == (seed == 0)
        if seed == 1:
            meta = stop["lanes"][str(i)]
            assert meta["stage"] == 5 and meta["rounds"] == 21
        assert len(list(lane.glob("stage??.json"))) == complete
        for t in range(1, complete+1):
            row = json.loads((lane/f"stage{t:02}.json").read_text())
            assert (row["seed"],row["arm"],row["stage"]) == (seed,arm,t)
            training.append(row)
        for file in sorted(lane.glob("round??_?.json")):
            t, j = int(file.name[5:7]), int(file.name[8])
            for r in json.loads(file.read_text()):
                for metric in ("history","weight"):
                    factors.append(dict(seed=seed,arm=arm,stage=t,round=j,stage_complete=int(t<=complete),
                                        layer=r["layer"],projection=r["projection"],metric=metric,**r[metric]))
    save("TRAINING.csv", training)
    save("PER_MATRIX.csv", factors)


def check():
    rows = index(read(ROOT/"TRAINING.csv"))
    reference = index([r for r in read(REPEAT/"PER_STAGE.csv") if r["basis"]=="rrs"])
    assert set(rows) == {(s, a, t) for s in (0,1) for a in ARMS[:2] for t in range(1,11 if s==0 else 6)}
    for (s,a,t), r in rows.items():
        c = counts(r)
        assert int(r["reload_ok"]) == 1
        ref = reference[s,"equal",t]
        assert all(int(ref[k]) == c[k] for k in (FIELDS[:-1] if t==1 else ("samples","old_n","new_n")))
        if t > 1:
            assert int(r["steps"]) == int(ref["local_steps"])
            assert r["visits"] == rows[s,ARMS[0],t]["visits"]
            assert 0 < int(r["visits"]) <= int(r["steps"])*16
            assert float(r["task_net"]) > 0 and int(r["factor_bytes"]) > 0
    groups = {}
    for r in read(ROOT/"PER_MATRIX.csv"):
        key = int(r["seed"]),r["arm"],int(r["stage"]),int(r["round"]),r["metric"]
        assert int(r["stage_complete"]) == int(key[:3] in rows)
        group = groups.setdefault(key,{})
        idx = int(r["layer"]), r["projection"]
        assert idx not in group
        own,cross,net = (float(r[k]) for k in ("own","cross","net"))
        assert abs(own+cross-net) <= 1e-9*(1+own+net)
        group[idx] = (own,cross,net)
    expected = {(s,a,t,j,m) for (s,a,t) in rows if t>1 for j in range(1,6) for m in ("history","weight")}
    expected.update((1,a,6,1,m) for a in ARMS[:2] for m in ("history","weight"))
    assert set(groups) == expected
    out = []
    for k, vals in sorted(groups.items()):
        assert set(vals) == set(itertools.product(range(12), ("Q","V")))
        own,cross,net = [math.fsum(v) for v in zip(*vals.values())]
        assert own>0 and abs(own+cross-net) <= 1e-9*(1+own+net)
        out.append(dict(seed=k[0],arm=k[1],stage=k[2],round=k[3],metric=k[4],
                        stage_complete=int(k[:3] in rows),own=own,cross=cross,net=net,cross_over_own=cross/own))
    save("PER_ROUND.csv",out)
    return rows


def close():
    data = archive()
    trained = check()
    assert not set(data) & set(trained)
    data.update(trained)
    complete = {k:r for k,r in data.items() if k[0] in (0,2)}
    tables = analyze(complete, (0,2))
    for stem, rows in zip(("PER_STAGE","SUMMARY","MATCH","MATCH_STAGE","DIRECT","SUPPORT","SEGMENTS"),
                          tables, strict=True):
        save(stem+".csv",rows)
    prefix, pts = [], {}
    for a in ARMS:
        group = []
        for t in range(1,6):
            d = counts(data[1,a,t])
            x = rates(d)
            assert d["samples"] == int(data[1,"equal",t]["samples"])
            prefix.append(dict(seed=1,arm=a,stage=t,**d,**{k+"_pct":v for k,v in x.items()}))
            if t>1:
                group.append(x)
        pts[a] = average(group)
    save("PREFIX_STAGE.csv",prefix)
    save("PREFIX.csv",[dict(seed=1, window="T2-T5", arm=a,**v) for a,v in pts.items()])
    save("PREFIX_MATCH.csv",match(pts,1,"T2-T5")+match(pts,1,"T2-T5",True))
    group = [r for r in tables[2] if r["rule"]=="adjacent" and r["selected"]]
    assert [r["seed"] for r in group] == [0,2]
    info = {k:mean(r[k] for r in group) for k in group[0] if k.startswith("d_")}
    save("COMPLETE_PAIR_MEAN.csv",[dict(seeds="0 and 2", count=2,**info)])
    save("GATE.csv",[dict(required=3, complete=2, partial_seed=1, last_verified_stage=5,
                          decision="NOT_EVALUABLE", reason="stopped_rate_variants")])
    print("Reviewed",len(complete),"full and",len(prefix),"prefix rows.",float(info["d_old"]),float(info["d_all_seen"]))


if __name__ == "__main__":
    if os.environ.get("INPUT_DIR"):
        collect(Path(os.environ["INPUT_DIR"]))
    close()
