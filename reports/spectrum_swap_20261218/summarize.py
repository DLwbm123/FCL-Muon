"""Prepare the preregistered paired contrasts from finished, verified shards."""
import csv
import math
from pathlib import Path
from itertools import permutations, product
from statistics import mean
import sys

ARMS=('adamw','equal')
WINDOWS={'T2':(2,), 'T3-4':(3,4), 'T5-9':tuple(range(5,10)), 'T10':(10,), 'T2-10':tuple(range(2,11))}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def values(r):
    n=lambda k:int(r[k])
    assert n('old_n')+n('new_n')==n('samples')
    assert n('old_hits')+n('new_hits')==n('hits')
    out={'all':100*n('hits')/n('samples')}
    for group,other in [('old','new'),('new','old')]:
        den=n(group+'_n')
        hit=n(group+'_hits')
        inside=n(group+'_within_hits')
        wrong=n(group+'_to_'+other)
        assert 0<=inside-hit<=wrong<=den-hit
        out.update({group:100*hit/den,group+'_within':100*inside/den,
                    group+'_lost':100*(inside-hit)/den,group+'_to_'+other:100*wrong/den})
    return out


def paired(cube):
    a,e=(cube[r,'native'] for r in ARMS)
    d=dict(A=a,E=e,D=e-a)
    for mode,name in [('shape','S'),('norm','N')]:
        first=cube['adamw',mode]-a
        second=e-cube['equal',mode]
        d[name+'_A']=first
        d[name+'_E']=second
        d[name]=(first+second)/2
    return d


def split(cube):
    # Bits are the direction, spectral shape and norm donors. Zero denotes A, one E.
    def f(x):
        r,s,n=x
        mode=('native','norm','shape','both')[2*int(s!=r)+int(n!=r)]
        return cube[ARMS[r],mode]
    parts=[0.,0.,0.]
    for order in permutations(range(3)):
        bits=[0,0,0]
        for i in order:
            before=f(bits)
            bits[i]=1
            parts[i]+=(f(bits)-before)/6
    assert math.isclose(sum(parts),f([1]*3)-f([0]*3),rel_tol=1e-9,abs_tol=1e-11)
    return dict(direction=parts[0],shape=parts[1],norm=parts[2])


def key(r):
    return int(r['seed']),int(r['stage']),r['arm'],r['mode']


def analyse(points,geom,windows):
    cells=('actual','one_step','joint','full')
    order=sorted(set(t for stages in windows.values()for t in stages))
    endpoint={(s,t,arm,mode) for s,t,arm in product(range(3),order,ARMS)
              for mode in (('native','norm','shape','both')if t==2 else ('native','norm','shape'))}
    assert len(geom)==len(endpoint) and {key(r)for r in geom}==endpoint
    assert len(points)==len(endpoint)*len(cells)
    assert {key(r)+(r['cell'],)for r in points}=={k+(c,)for k,c in product(endpoint,cells)}
    cubes={}
    for r in points+geom:
        s,t,arm,mode=key(r)
        measures=values(r) if 'cell' in r else {k:float(r[k])for k in
            ('U','I','I_over_U','full_I','current_mse','mu_total','scatter_innovation')}
        for metric,v in measures.items():
            cubes.setdefault((r.get('cell','geometry'),metric,s,t),{})[arm,mode]=v
    raw={}
    t2=[]
    for (cell,metric,s,t),cube in sorted(cubes.items()):
        raw[cell,metric,s,t]=paired(cube)
        if t==2:
            t2.append(dict(cell=cell,metric=metric,seed=s,D=raw[cell,metric,s,t]['D'],**split(cube)))
    keys=list(next(iter(raw.values())))
    export=[dict(cell=c,metric=m,seed=s,stage=t,**d)for (c,m,s,t),d in raw.items()]
    out=[]
    gate=[]
    for cell,metric in sorted({k[:2]for k in raw}):
        for window,stages in windows.items():
            per=[{k:mean(raw[cell,metric,s,t][k] for t in stages)for k in keys}for s in range(3)]
            avg={k:mean(y[k]for y in per)for k in keys}
            base=dict(cell=cell,metric=metric,window=window)
            for seed,r in enumerate(per):
                out.append(dict(**base,seed=seed,**r))
            out.append(dict(**base,seed='mean',**avg))
            if window=='T2':
                d=avg['D']
                # A concordant seed must also share the aggregate native sign.
                concordant=sum(all(r[k]*d>0 for k in ('D','S_A','S_E'))for r in per)
                ok=(d!=0 and avg['S_A']*d>0 and avg['S_E']*d>0 and concordant>=2
                    and abs(avg['S'])>=0.5*abs(d) and abs(avg['S'])>abs(avg['N']))
                gate.append(dict(**base,**avg,concordant=concordant,pass_shape=int(ok)))
    return export,out,t2,gate


def assemble(src,dst,early=False):
    indices=range(6 if early else 12)
    def merge(stem):
        return [r for i in indices for r in read(src/f'{stem}_{i}.csv')]
    verified=merge('verified')
    assert len(verified)==len(indices)
    for i,r in enumerate(verified):
        assert (int(r['seed']),r['arm'])==((i%6)//2,ARMS[i%2])
        assert int(r['native_matches'])==(4 if i<6 else 36)
        if i>=6:
            assert float(r['terminal_abs'])==0.
    blocks=merge('blocks')
    assert len(blocks)==(6 if early else 54)*24
    assert len({tuple(r[k] for k in ('seed','arm','stage','layer','block'))for r in blocks})==len(blocks)
    points,geom=merge('points'),merge('diag')
    paired_rows,windows,t2,gate=analyse(points,geom,{'T2':(2,)}if early else WINDOWS)
    dst.mkdir(exist_ok=True,parents=True)
    for name,rows in [('PER_STAGE',points),('GEOMETRY',geom),('BLOCKS',blocks),('CHECKS',verified),
                      ('PAIRED_STAGE',paired_rows),('WINDOWS',windows),('T2_ATTRIBUTION',t2),('T2_GATE',gate)]:
        save(dst/(name+'.csv'),rows)


if __name__=='__main__':
    assemble(Path(sys.argv[1]),Path(sys.argv[2]),'--early' in sys.argv[3:])
