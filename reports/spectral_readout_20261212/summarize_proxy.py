"""Compute the frozen gate on training folds."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
def analyze(path):
    data = list(csv.DictReader(path.open()))
    x = defaultdict(dict)
    for r in data:
        key = (int(r['seed']),int(r['stage']))
        assert key not in x[r['arm']]
        n, h, inside, cross, other = [int(r[k]) for k in ('samples','hits','new_within_hits','new_to_old','other_new')]
        assert n==h+cross+other and h<=inside<=n
        x[r['arm']][key] = [100*v/n for v in (h,inside,cross,other)]
    assert len(x)==6
    expected = {(s,t) for s in (0,1) for t in range(2,11)}
    out = []
    for arm,z in x.items():
        assert set(z)==expected
        delta = {k:[a-b for a,b in zip(z[k],x['lda'][k])] for k in z}
        d = [mean(c) for c in zip(*delta.values())]
        each = [mean(delta[k][0] for k in z if k[0]==s) for s in (0,1)]
        out.append(dict(arm=arm, accuracy=mean(a[0] for a in z.values()), seed0_pp=each[0],seed1_pp=each[1],
                        all_pp=d[0],within_pp=d[1],to_old_pp=d[2],to_other_new_pp=d[3],
                        gate=min(each)>0 and d[0]>=.25 and d[1]>=-.1))
    with (path.parent/'PROXY_SUMMARY.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    print('Selected',max((r for r in out if r['gate']),key=lambda r:(r['all_pp'],r['arm'].startswith('lda'),not r['arm'].endswith('angle')),default=None))
    for row in out:
        print(*(round(v,4) if isinstance(v,float) else v for v in row.values()))

if __name__=='__main__':
    analyze(root/'PROXY.csv')
