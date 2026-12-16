"""Post hoc endpoint geometry on detached aggregate factors, no data forward or fitting."""
import csv
import math
from pathlib import Path
import torch

torch.set_num_threads(2)
base = Path.cwd()
rows = []
for seed in (0,2):
    for t in (3,6,8):
        arms = ("E","D","H","U","X")
        snap = {a: torch.load(base/f"point_{seed}_{t}_{a}.pt", map_location="cpu", weights_only=True)
                for a in arms}
        for a,v in snap.items():
            assert (v["seed"],v["stage"],v["mode"]) == (seed,t,a)
            assert torch.equal(v["A"], snap["E"]["A"])
        A = snap["E"]["A"].double().repeat_interleave(2, dim=0)
        G = A@A.mT
        B = {a:x["B"].double() for a,x in snap.items()}

        def inner(x,y):
            return float(((x@G)*y).sum())

        def norm(x):
            return math.sqrt(inner(x,x))

        def cosine(x,y):
            return max(-1.,min(1.,inner(x,y)/(norm(x)*norm(y))))

        line = B["D"]-B["E"]
        for a in ("H","U","X"):
            diff = B[a]-B["E"]
            frac = inner(diff,line)/inner(line,line)
            rem = diff-frac*line
            assert abs(inner(rem,line)) < 1e-10
            ratio = norm(B[a]-B["D"])/norm(line)
            length = norm(diff)/norm(line)
            assert abs(ratio**2 - ((1-frac)**2 + inner(rem,rem)/inner(line,line))) < 1e-9
            rows.append(dict(seed=seed,stage=t,arm=a,
                             relative_to_E=norm(diff)/norm(B["E"]),
                             aggregated_angle_E=math.degrees(math.acos(cosine(B[a],B["E"]))),
                             aggregated_angle_D=math.degrees(math.acos(cosine(B[a],B["D"]))),
                             length_over_ED=length,cosine_ED=cosine(diff,line),
                             along_ED=frac,orthogonal_over_ED=norm(rem)/norm(line),
                             remaining_to_D=ratio))
with (base/"geometry.csv").open("w",newline="") as handle:
    out=csv.DictWriter(handle,fieldnames=rows[0].keys(),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
print("Endpoint projections verified",len(rows))
