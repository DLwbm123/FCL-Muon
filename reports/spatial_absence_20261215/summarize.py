"""Recompute the screen from public aggregate counts, using only the standard library."""
import csv
from itertools import combinations
import math
from pathlib import Path
from statistics import mean

POINTS=((0,3),(0,6),(1,3),(1,6))
ARMS=('F','L','H','E','O')
CONTROLS=('wrong','history','drift','residual')
PREDICTORS=('proxy',*CONTROLS,'refit')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def concord(pairs,name):
    outcomes=[]
    for i,j in pairs:
        target=int(j['old_hits'])-int(i['old_hits'])
        if not target:
            continue
        d=float(i[name])-float(j[name])
        outcomes.append(.5 if d==0 else float(d*target>0))
    return mean(outcomes) if outcomes else .5


def summarize(root,raw=False):
    root=Path(root)
    tables={}
    for name,base in [('PREDICTIONS','lock'),('OBSERVED','test'),('FOLDS','folds'),('CHECKS','check')]:
        if raw:
            tables[name]=[r for s,t in POINTS for r in read(root/f'{base}_{s}_{t}.csv')]
            write(root/(name+'.csv'),tables[name])
        else:
            tables[name]=read(root/(name+'.csv'))
    summary=[]
    for s,t in POINTS:
        def select(name):
            return [r for r in tables[name] if (int(r['seed']),int(r['stage']))==(s,t)]
        preds,test,folds,check=map(select,('PREDICTIONS','OBSERVED','FOLDS','CHECKS'))
        assert len(preds)==len(test)==5 and len(folds)==45 and len(check)==1
        assert int(check[0]['test_loaded'])==0
        assert max(float(check[0][x]) for x in ('max_abs_reference','max_projector'))<=1.e-5
        assert all(float(r['max_norm_error'])<=1.e-5 for r in preds)
        assert all(float(r['replay_error'])<=1.e-5 for r in test)
        assert {r['old_n'] for r in test}=={test[0]['old_n']} and len(set(r['new_n'] for r in test))==1
        assert tuple(x['arm'] for x in preds)==tuple(x['arm'] for x in test)==ARMS
        assert all(int(r['hits'])==int(r['old_hits'])+int(r['new_hits']) for r in test)
        cells=[{**i,**j} for i,j in zip(preds,test,strict=True)]
        assert all(math.isfinite(float(row[x])) for row in cells for x in PREDICTORS)
        aligned=[r for r in folds if r['fold']==r['source']]
        assert len(aligned)==15 and all(int(r['n'])>0 and int(r['source_seen'])==0 for r in aligned)
        for row in cells:
            for field,metric,same in [('proxy','risk',True),('refit','refit_risk',True),('wrong','risk',False)]:
                def proxy(a):
                    return mean(float(r[metric]) for r in folds if r['arm']==a and (r['fold']==r['source'])==same)
                assert abs(proxy(row['arm'])-proxy('F')-float(row[field]))<1.e-8
        chosen=min(cells,key=lambda row:float(row['proxy']))
        assert int(chosen['selected']) and sum(int(x['selected']) for x in preds)==1
        fed=cells[0]
        def delta(key,n):
            return 100*(int(chosen[key])-int(fed[key]))/int(fed[n])
        pairs=list(combinations(cells,2))
        count=sum(i['old_hits']!=j['old_hits'] for i,j in pairs)
        total_query=sum(int(r['n']) for r in aligned if r['arm']=='F')
        summary.append(dict(seed=s,stage=t,comparable=count,queries=total_query,
            **{f:concord(pairs,f) for f in PREDICTORS},step=.5,choice=chosen['arm'],
            old_pp=delta('old_hits','old_n'),new_pp=delta('new_hits','new_n'),all_pp=delta('hits','samples'),
            old_within_pp=delta('old_within_hits','old_n'),new_within_pp=delta('new_within_hits','new_n')))
    write(root/'BY_POINT.csv',summary)
    means={k:mean(row[k] for row in summary) for k in summary[0] if k not in ('seed','stage','choice','comparable','queries')}
    best=max(CONTROLS,key=means.get)
    gap=means['proxy']-means[best]
    wins=sum(r['proxy']>.5 for r in summary)
    valid=sum(r['comparable']>0 for r in summary)
    ok=valid==4 and means['proxy']>=.65 and wins>=3 and gap>=.05 and means['old_pp']>0 and means['new_pp']>=-.25
    gate=dict(**means,strongest=best,gap=gap,above_half=wins,valid=valid,passed=int(ok))
    write(root/'GATE.csv',[gate])
    print(summary,gate,flush=True)


if __name__=='__main__':
    import sys
    summarize(Path(__file__).resolve().parent,'--raw' in sys.argv)
