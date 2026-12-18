"""Join published native counts and energies. No inference or test selection."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYNC = HERE.parent/'sync_compatibility_20261215'
HISTORY = HERE.parent/'history_propagation_20261217'
FIELDS = ('samples','hits','old_n','new_n','old_hits','new_hits','old_within_hits',
          'new_within_hits','old_to_new','new_to_old','old_gain','old_loss','new_gain','new_loss')


def rows(p):
    with p.open() as f:
        for r in csv.DictReader(f):
            if (r.get('dataset','ir')=='ir' and r.get('condition','default')=='default'
                    and r['basis']=='rrs' and r['arm'] in ('adamw','equal') and int(r['stage'])>1):
                yield (r['seed'],r['arm'],r['stage']), r


def build():
    out = {}
    for k,r in rows(HISTORY/'PER_STAGE.csv'):
        out[k+(r['cell'],)] = r
    assert len(out)==162
    for k,r in rows(SYNC/'PER_STAGE.csv'):
        if r['cell']=='full':
            out[k+('full',)]=r
    energy={}
    for k,r in rows(SYNC/'DRIFT.csv'):
        c=int(r['old_classes'])
        if r['mode']=='oat64':
            energy[k]={'U':float(r['raw_ss'])/c,'I':float(r['residual_ss'])/c}
    for k,r in rows(HISTORY/'GEOMETRY.csv'):
        assert abs(energy[k]['I']-float(r['mu_innovation']))<1e-10
    assert len(out)==216 and len(energy)==54
    return [dict(seed=k[0],arm=k[1],stage=k[2],cell=k[3],**{f:r[f]for f in FIELDS},
                 **energy[k[:3]]) for k,r in out.items()]


if __name__=='__main__':
    import sys
    body=build()
    with Path(sys.argv[1]).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=body[0],lineterminator='\n')
        w.writeheader()
        w.writerows(body)
