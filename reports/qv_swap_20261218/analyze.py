"""Assemble 12 new endpoints with 12 verified T2 anchors. Pure standard library."""
import csv
import math
from pathlib import Path
from itertools import product
from statistics import mean
import sys

ARMS=('adamw','equal')
MODES=('native','q_only','v_only','shape')
CELLS=('actual','one_step','joint','full')
GRID=('AA','EA','AE','EE')
GEO=('U','I','I_over_U','full_I','current_mse','scatter_innovation')
KEYS=('all','old','new','old_within','new_within','old_lost','new_lost','old_to_new','new_to_old')
METRICS=GEO+KEYS+tuple(c+'_'+m for c in CELLS[1:] for m in KEYS)
COUNTS=('samples','hits','old_n','old_hits','new_n','new_hits','old_within_hits',
        'new_within_hits','old_to_new','new_to_old')
EPS=1e-12


def read(path):
    with path.open(encoding='utf-8',newline='')as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open('w',encoding='utf-8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def ident(r):
    assert int(r['stage'])==2
    return int(r['seed']),r['arm'],r['mode']


def grid(arm,mode):
    # qv labels denote actual spectrum donors, independent of receiver.
    return (GRID if arm=='adamw' else GRID[::-1])[MODES.index(mode)]


def collect(src,dst):
    def shards(stem,size):
        entries=[]
        for i in range(6):
            part=read(src/f'{stem}_{i}.csv')
            assert len(part)==size and all(ident(r)[:2]==(i//2,ARMS[i%2]) for r in part)
            assert {r['mode']for r in part}=={'q_only','v_only'}
            entries.extend(part)
        return entries
    checks=shards('verified',2)
    assert len(set(map(ident,checks)))==12
    for r in checks:
        assert tuple(int(r[k])for k in ('changed','unchanged','basis_equal','anchors'))==(12,12,24,4)
        assert all(0<=float(r[k])<1e-5 for k in ('max_norm_relative','spectrum_relative','physical_relative'))
        assert int(r['test_loaded'])==2*1259
    anchors=read(src/'prior_points.csv')
    prior=read(src/'prior_diag.csv')
    assert len(anchors)==48 and len(prior)==12
    assert {r['mode']for r in anchors+prior}=={'native','shape'}
    points=anchors+shards('points',8)
    diag=prior+shards('diag',2)
    assert len(diag)==24 and len(points)==96
    save(dst/'CHECKS.csv',checks)
    save(dst/'GEOMETRY.csv',diag)
    save(dst/'READOUTS.csv',points)


def scores(r):
    x={k:int(r[k])for k in COUNTS}
    assert (x['samples'],x['old_n'],x['new_n'])==(1259,543,716)
    assert x['old_hits']+x['new_hits']==x['hits']
    out={'all':100*x['hits']/x['samples']}
    for group,other in [('old','new'),('new','old')]:
        n=x[group+'_n']
        inside=x[group+'_within_hits']
        y=x[group+'_hits']
        label=group+'_to_'+other
        assert 0<=y<=inside<=n and inside-y<=x[label]<=n-y
        out.update({group:100*y/n,group+'_within':100*inside/n,
                    group+'_lost':100*(inside-y)/n,label:100*x[label]/n})
    return out


def endpoints(dst):
    geo=read(dst/'GEOMETRY.csv')
    pts=read(dst/'READOUTS.csv')
    observed={ident(r):r for r in geo}
    table={ident(r)+(r['cell'],):r for r in pts}
    assert len(geo)==len(observed)==24 and set(observed)==set(product(range(3),ARMS,MODES))
    assert len(pts)==len(table)==96 and set(table)==set(product(range(3),ARMS,MODES,CELLS))
    ans=[]
    for seed,arm,mode in product(range(3),ARMS,MODES):
        key=seed,arm,mode
        r=observed[key]
        assert float(r['mu_previous'])==float(r['scatter_previous'])==0.
        assert math.isclose(float(r['I']),float(r['mu_innovation']),rel_tol=1e-8)
        assert math.isclose(float(r['I'])/float(r['U']),float(r['I_over_U']),rel_tol=1e-8)
        row=dict(seed=seed,stage=2,arm=arm,mode=mode,
                 source='archive' if mode in ('native','shape')else 'new',
                 spectra=grid(arm,mode),**{k:float(r[k])for k in GEO})
        actual=table[key+('actual',)]
        for field in COUNTS:
            assert actual[field]==table[key+('one_step',)][field]
            row[field]=int(actual[field])
        for cell in CELLS:
            prefix='' if cell=='actual' else cell+'_'
            row.update({prefix+k:v for k,v in scores(table[key+(cell,)]).items()})
        assert all(math.isfinite(row[m])for m in METRICS)
        ans.append(row)
    return ans


def contrast(y):
    aa,ea,ae,ee=[y[k]for k in GRID]
    q0,q1=ea-aa,ee-ae
    v0,v1=ae-aa,ee-ea
    q,v=(q0+q1)/2,(v0+v1)/2
    inter=ee-ea-ae+aa
    assert abs((q+v)-(ee-aa))<1e-9 and abs(q1-q0-inter)<1e-9 and abs(v1-v0-inter)<1e-9
    return dict(**y,q_at_A=q0,q_at_E=q1,v_at_A=v0,v_at_E=v1,
                phi_Q=q,phi_V=v,joint=ee-aa,J=inter,abs_J=abs(inter),abs_joint=abs(ee-aa))


def avg(rows,fields):
    return {k:mean(r[k]for r in rows)for k in fields}


def dominant(r):
    q,v=r['phi_Q'],r['phi_V']
    if q < -EPS and abs(q)>abs(v)+EPS:
        return 'Q'
    if v < -EPS and abs(v)>abs(q)+EPS:
        return 'V'
    return 'none'


def paired(data):
    groups={(r['seed'],r['arm'],r['spectra']):r for r in data}
    assert len(groups)==24
    effects=[]
    for metric in METRICS:
        local=[]
        for seed,arm in product(range(3),ARMS):
            c=contrast({k:groups[seed,arm,k][metric] for k in GRID})
            local.append(dict(metric=metric,seed=seed,arm=arm,**c))
        fields=list(c)
        effects+=local
        for s in (*range(3),'mean'):
            for a in (*ARMS,'mean'):
                if s!='mean' and a!='mean':
                    continue
                take=[x for x in local if (s=='mean' or x['seed']==s)and(a=='mean' or x['arm']==a)]
                effects.append(dict(metric=metric,seed=s,arm=a,**avg(take,fields)))
    return effects

def decision(effects):
    table={(r['metric'],r['seed'],r['arm']):r for r in effects}
    rows=[]
    for k in ('I','new_within'):
        m=table[k,'mean','mean']
        who=dominant(m)
        q,v=map(abs,(m['phi_Q'],m['phi_V']))
        share=max(q,v)/(q+v) if q+v>EPS else 0.
        by_arm=[dominant(table[k,'mean',a])for a in ARMS]
        by_seed=[dominant(table[k,s,'mean'])for s in range(3)]
        large=m['abs_J']>=m['abs_joint']-EPS
        ok=who!='none' and share+EPS>=2/3 and set(by_arm)=={who} and not large
        rows.append(dict(metric=k,dominant=who,share=share,
                         arm_A=by_arm[0],arm_E=by_arm[1],seed0=by_seed[0],seed1=by_seed[1],
                         seed2=by_seed[2],mean_abs_J=m['abs_J'],mean_abs_joint=m['abs_joint'],
                         strong_interaction=int(large),criterion=int(ok)))
    n=sum(all(r['dominant']!='none' and r[f'seed{s}']==r['dominant']for r in rows)for s in range(3))
    opposite={r['dominant']for r in rows}=={'Q','V'}
    for r in rows:
        r.update(opposite=int(opposite),consistent_seeds=n,
                 separated=int(opposite and n>=2 and all(x['criterion'] for x in rows)))
    return rows


def analyse(dst):
    points=endpoints(dst)
    effects=paired(points)
    gates=decision(effects)
    save(dst/'PER_ENDPOINT.csv',points)
    save(dst/'EFFECTS.csv',effects)
    save(dst/'GATE.csv',gates)
    save(dst/'SUMMARY.csv',[r for r in effects if r['seed']==r['arm']=='mean'])
    mixed=[]
    for row in effects:
        if row['arm']!='mean':
            continue
        for cand in ('EA','AE'):
            mixed.append(dict(seed=row['seed'],metric=row['metric'],spectra=cand,level=row[cand],
                              minus_AA=row[cand]-row['AA'],minus_EE=row[cand]-row['EE']))
    save(dst/'MIXED.csv',mixed)
    return gates


if __name__=='__main__':
    assert __debug__
    out=Path(__file__).resolve().parent
    if len(sys.argv)>1:
        collect(Path(sys.argv[1]),out)
    print(analyse(out))
