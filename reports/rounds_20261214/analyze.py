"""Recompute comparisons solely from the public integer counts. No third-party dependencies."""
import csv
import math
import sys
from pathlib import Path
from statistics import mean

SEEDS=range(3)
PERIODS={'main':range(2,11),'early':range(2,5),'middle':range(5,8),
         'late':range(8,11),'end':[10]}


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def emit(path,table):
    with path.open('w',encoding='utf-8',newline='') as handle:
        wr=csv.DictWriter(handle,fieldnames=list(table[0]),lineterminator='\n')
        wr.writeheader()
        wr.writerows(table)


def integer(rows):
    return [{k:(int(v) if k not in ('arm','group') else v) for k,v in x.items()} for x in rows]


def rates(r):
    h,o,v=r['hits'],r['old_hits'],r['new_hits']
    n,k,l=r['samples'],r['old_n'],r['new_n']
    assert h==o+v and n==k+l and 0<=h<=n
    assert 0<=o<=r['old_within_hits']<=k and 0<=v<=r['new_within_hits']<=l
    assert r['prior_kept']+r['prior_lost']==r['prior_hits']
    assert r['prior_kept']+r['prior_gained']==o
    assert 0<r['common_hits']<=r['prior_hits']<=k
    assert r['common_kept']<=r['prior_kept'] and r['common_kept']<=r['common_hits']
    return dict(all=100*h/n,old=100*o/k,new=100*v/l,old_within=100*r['old_within_hits']/k,
                new_within=100*r['new_within_hits']/l,old_to_new=100*r['old_to_new']/k,
                new_to_old=100*r['new_to_old']/l,old_stolen=100*(r['old_within_hits']-o)/k,
                new_stolen=100*(r['new_within_hits']-v)/l,centered=100*r['centered_hits']/n,
                own_keep=100*r['prior_kept']/r['prior_hits'],
                common_keep=100*r['common_kept']/r['common_hits'])


def analyze(source,dest):
    rows=integer(read(source/'PER_STAGE.csv'))
    data={(r['seed'],r['stage'],r['arm']):r for r in rows}
    assert len(data)==len(rows)==60
    for g in integer(read(source/'FLOWS.csv')):
        f,w=[data[g['seed'],g['stage'],a] for a in 'FW']
        k=g['group']
        assert g['samples']==f[k+'_n']==w[k+'_n']
        assert g['net_hits']==g['direct']+g['other']==w[k+'_hits']-f[k+'_hits']
        before=[f[k+'_hits'],f[k+'_within_hits']-f[k+'_hits'],g['samples']-f[k+'_within_hits']]
        after=[w[k+'_hits'],w[k+'_within_hits']-w[k+'_hits'],g['samples']-w[k+'_within_hits']]
        for i,a in enumerate('HJI'):
            assert sum(g[a+'_to_'+b] for b in 'HJI')==before[i]
            assert sum(g[b+'_to_'+a] for b in 'HJI')==after[i]
    cohorts=integer(read(source/'COHORTS.csv'))
    assert len(cohorts)==330
    for key,x in data.items():
        seed,t,arm=key
        group=[r for r in cohorts if (r['seed'],r['stage'],r['arm'])==key]
        assert sorted(r['source'] for r in group)==list(range(1,t+1))
        assert sum(r['samples'] for r in group)==x['samples']
        assert sum(r['hits'] for r in group)==(x['hits'] if t>1 else x['t1_merged_hits'])
        assert all(r['kept']+r['lost']==r['source_hits'] and
                   r['kept']+r['recovered']==r['hits'] for r in group)
        if t>1:
            prior=data[seed,t-1,arm]
            assert x['prior_hits']==(prior['hits'] if t>2 else prior['t1_merged_hits'])
    paired=[]
    for s in SEEDS:
        assert data[s,1,'F']['hits']==data[s,1,'W']['hits']
        for t in PERIODS['main']:
            f,w=[data[s,t,a] for a in 'FW']
            assert f['common_hits']==w['common_hits']
            rf,rw=rates(f),rates(w)
            for arm,row in [('F',rf),('W',rw)]:
                first,=[v for v in cohorts if v['seed']==s and v['stage']==t and v['source']==1 and v['arm']==arm]
                row['t1_accuracy']=100*first['hits']/first['samples']
                row['t1_keep']=100*first['kept']/first['source_hits']
            delta={k:rw[k]-rf[k] for k in rf}
            assert math.isclose(delta['all'],(delta['old']*f['old_n']+delta['new']*f['new_n'])/f['samples'],abs_tol=1e-10)
            paired.append(dict(seed=s,stage=t,old_net=w['old_hits']-f['old_hits'],
                       new_net=w['new_hits']-f['new_hits'],common_net=w['common_kept']-f['common_kept'],
                       **{k+'_pp':v for k,v in delta.items()}))
    emit(dest/'PAIRED.csv',paired)
    summary=[]
    for seed in [*SEEDS,'mean']:
        seeds=[seed] if seed!='mean' else SEEDS
        for window,stages in PERIODS.items():
            rec={}
            for arm in 'FW':
                values=[]
                for s in seeds:
                    for t in stages:
                        r=rates(data[s,t,arm])
                        first,=[v for v in cohorts if v['seed']==s and v['stage']==t and v['source']==1 and v['arm']==arm]
                        r['t1_accuracy']=100*first['hits']/first['samples']
                        r['t1_keep']=100*first['kept']/first['source_hits']
                        values.append(r)
                rec[arm]={k:mean(r[k] for r in values) for k in values[0]}
                if window=='main':
                    rec[arm]['ten']=mean(100*data[s,i,arm]['hits']/data[s,i,arm]['samples']
                                         for s in seeds for i in range(1,11))
                else:
                    rec[arm]['ten']=None
            diff={k:(rec['W'][k]-rec['F'][k] if rec['W'][k] is not None else None) for k in rec['F']}
            if window=='main':
                assert abs(diff['ten']-.9*diff['all'])<1e-10
            for name,r in [('F',rec['F']),('W',rec['W']),('W-F',diff)]:
                summary.append(dict(seed=seed,window=window,arm=name,**r))
    emit(dest/'SUMMARY.csv',summary)
    d={(r['seed'],r['window']):r for r in summary if r['arm']=='W-F'}
    main=d['mean','main']
    checks=[]
    def test(group,item,value,op,threshold):
        yes={'>':value>threshold,'>=':value>=threshold,'<':value<threshold,
             '<=':value<=threshold}[op]
        checks.append(dict(group=group,metric=item,value=value,comparison=op,threshold=threshold,passed=int(yes)))
        return yes
    test('replace','main_all_pp',main['all'],'>=',.15)
    test('replace','positive_seeds',sum(d[s,'main']['all']>0 for s in SEEDS),'>=',2)
    test('replace','main_new_pp',main['new'],'>',0)
    test('replace','main_old_pp',main['old'],'>=',-.05)
    test('replace','late_old_pp',d['mean','late']['old'],'>=',-.10)
    ok=all(r['passed'] for r in checks)
    cnt=0
    for s in SEEDS:
        late=d[s,'late']
        label='drift_'+str(s)
        j=test(label,'late_old_pp',late['old'],'<=',-.20)
        k=test(label,'late_minus_early_old_pp',late['old']-d[s,'early']['old'],'<=',-.20)
        l=test(label,'late_common_keep_pp',late['common_keep'],'<',0)
        cnt+=int(j and k and l)
    drift=test('drift','eligible_seeds',cnt,'>=',2)
    emit(dest/'GATE.csv',checks)
    print('replace',ok,'late loss',drift,'seed count',cnt)
    for r in summary:
        if r['window']=='main' or (r['seed']=='mean' and r['arm']=='W-F'):
            print(r['seed'],r['window'],r['arm'],*(round(r[k],5) for k in ['all','old','new','common_keep','centered']))


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    analyze(root,Path(sys.argv[1]) if len(sys.argv)>1 else root)
