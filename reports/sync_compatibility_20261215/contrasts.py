"""Descriptive decompositions computed directly from the published stage counts.

No new threshold or change to the protocol. The unit is a percentage point.
"""
from fractions import Fraction
from statistics import mean
from pathlib import Path
from assemble import read, write

BASE=Path(__file__).resolve().parent
CELLS=('actual','center','scatter','joint','full')
PERIOD=range(2,11)


def compute(root=BASE):
    counts={(r['basis'],r['arm'],int(r['seed']),r['cell'],int(r['stage'])):r
            for r in read(root/'PER_STAGE.csv')
            if r['dataset']=='ir' and r['arm'] in ('adamw','equal')}
    assert len(counts)==600
    values={}
    for (basis,arm,seed,cell,t),r in counts.items():
        if t==1:
            continue
        def pc(n,d):
            return Fraction(100*int(r[n]),int(r[d]))
        row={'aia2':pc('hits','samples')}
        for group in ('old','new'):
            acc=pc(group+'_hits',group+'_n')
            within=pc(group+'_within_hits',group+'_n')
            assert 0<=acc<=within<=100
            row[group]=acc
            row[group+'_within']=within
            row[group+'_lost_to_other']=within-acc
        values[basis,arm,seed,cell,t]=row

    specs=[('basis_given_adamw',('rrs','adamw'),('pca','adamw')),
           ('basis_given_equal',('rrs','equal'),('pca','equal')),
           ('update_given_rrs',('rrs','equal'),('rrs','adamw')),
           ('update_given_pca',('pca','equal'),('pca','adamw'))]
    rows=[]
    for name,pos,neg in specs:
        for cell in CELLS:
            for seed in [0,1,2,'mean']:
                ss=range(3) if seed=='mean' else [seed]
                dif=[]
                for s in ss:
                    for t in PERIOD:
                        a=values[(*pos,s,cell,t)]
                        b=values[(*neg,s,cell,t)]
                        dif.append({k:a[k]-b[k] for k in a})
                row={k:mean(x[k] for x in dif) for k in dif[0]}
                for g in ('old','new'):
                    assert row[g]==row[g+'_within']-row[g+'_lost_to_other']
                rows.append(dict(contrast=name,cell=cell,seed=seed,
                                 **{k:float(v) for k,v in row.items()}))
    cross={(r['contrast'],r['cell'],str(r['seed'])):r for r in rows}
    for row in read(root/'INTERACTION.csv'):
        if row['metric']!='aia2':
            continue
        for c in CELLS:
            def get(w):
                return cross[w,c,row['seed']]['aia2']
            v=float(row['i_'+c])
            assert abs(v-get('basis_given_equal')+get('basis_given_adamw'))<1e-10
            assert abs(v-get('update_given_rrs')+get('update_given_pca'))<1e-10
    write(root/'CONTRASTS.csv',rows)


if __name__=='__main__':
    compute()
