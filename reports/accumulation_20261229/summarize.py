"""Reproduce the frozen tests from published counts, without model or image files."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT/'records'
REFERENCE = ROOT.parent/'decision_20261229'/'records'
SEEDS, STAGES = (0,1,2), (3,6,8)
X = ('X1','X2','X3','X4')
ARMS = ('FF','FW','Early','Late','Last','Norm','Cal',*X,'G125','G150','G200')
CELLS = [a+b for a in 'HJI' for b in 'HJI']


def read(path):
    return json.loads(path.read_text())


def dump(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def check_flow(a,sizes):
    assert len(sizes)==len(a['by_client'])==10
    assert sum(sizes)==a['n']==sum(a[k] for k in CELLS)
    for n,row in zip(sizes,a['by_client']):
        assert set(row)==set(CELLS) and sum(row.values())==n and min(row.values())>=0
    for k in CELLS:
        assert a[k]==sum(r[k] for r in a['by_client'])


def metrics(x):
    d=x['JH']-x['HJ']
    t=d+x['IH']-x['HI']
    w=x['IH']+x['IJ']-x['HI']-x['JI']
    return dict(n=x['n'],**{k:x[k] for k in CELLS},direct=d,total=t,within=w,
                direct_pp=100*d/x['n'],total_pp=100*t/x['n'],within_pp=100*w/x['n'])


def reduce_point(x):
    seed,t=x['seed'],x['stage']
    ref=read(REFERENCE/f'point_{seed}_{t}.json')
    g=x['geometry']
    solve=x['solver']
    lock=x['lock']
    assert x['sizes']==ref['sizes'] and solve['visits']==ref['visits']==25*sum(x['sizes']['P'])
    assert x['reference_verified'] and x['test_loaded']==0
    assert solve['perm']=={k:r['permutation'] for k,r in ref['solver'].items()}
    assert len(solve['rounds'])==5 and all(set(r)=={'W',*X} for r in solve['rounds'])
    assert max(solve['errors'].values())<=1e-5 and max(g['fp32_errors'].values())<=1e-5
    assert lock['scales']==dict(FF=1.,G125=1.25,G150=1.5,G200=2.,Norm=g['s'])
    assert all(len(y)==5 for y in g['cosines']) and len(g['round_norms'])==5
    sq=sum(z*z for z in g['round_norms'])
    pair_sum=sum(g['round_norms'][i]*g['round_norms'][j]*(c or 0.)
                 for i,row in enumerate(g['cosines']) for j,c in enumerate(row))
    assert math.isclose(pair_sum/sq,g['rho'],rel_tol=1e-8,abs_tol=1e-10)
    detail,retention=[],[]
    for split in ['Q','V']:
        tab=x['flows'][split]
        sizes=x['sizes'][split]
        assert set(tab)==set(ARMS) and tab['Cal']==tab[lock['chosen']]
        assert tab['FF']==ref['flows'][split]['F'] and tab['Last']==ref['flows'][split]['W']
        for a in ARMS:
            row=tab[a]
            check_flow(row,sizes)
            for i,y in enumerate(row['by_client']):
                for h in 'HJI':
                    assert sum(y[h+j] for j in 'HJI')==tab['FF']['by_client'][i][h+h]
            detail.append(dict(seed=seed,stage=t,split=split,arm=a,**metrics(row)))
        first=x['first'][split]
        check_flow(first,sizes)
        z=x['retained'][split]
        assert z['total']==first['JH']==sum(z[k] for k in CELLS)
        assert all(0<=z[k]<=tab['FW'][k] for k in CELLS)
        retention.append(dict(seed=seed,stage=t,split=split,n=first['n'],first_JH=first['JH'],
                              first_HJ=first['HJ'],FF_H=z['HH']+z['HJ']+z['HI'],
                              FF_J=z['JH']+z['JJ']+z['JI'],FF_I=z['IH']+z['IJ']+z['II'],
                              FW_recovered=z['JH']+z['IH'],**{k:z[k] for k in CELLS}))
    q=x['flows']['Q']
    hits={a:q[a]['HH']+q[a]['JH']+q[a]['IH'] for a in [*lock['scales'],'FW']}
    chosen=min(lock['scales'],key=lambda a:(abs(hits[a]-hits['FW']),lock['scales'][a]))
    assert hits==lock['hits'] and chosen==lock['chosen'] and lock['beta']==lock['scales'][chosen]
    assert lock['gap']==hits[chosen]-hits['FW']
    v={row['arm']:row for row in detail if row['split']=='V'}
    paired=100*(v['FW']['direct']-mean(v[k]['direct'] for k in X))/v['FF']['n']
    row=dict(seed=seed,stage=t,nQ=q['FF']['n'],nV=v['FF']['n'],Q_JH=q['FW']['JH'],
             JH=v['FW']['JH'],HJ=v['FW']['HJ'],direct_pp=v['FW']['direct_pp'],
             total_pp=v['FW']['total_pp'],within_pp=v['FW']['within_pp'],FW_minus_X_pp=paired,
             FW_minus_Norm_pp=v['FW']['total_pp']-v['Norm']['total_pp'],
             FW_minus_Cal_pp=v['FW']['total_pp']-v['Cal']['total_pp'],
             chosen=chosen,beta=lock['beta'],Q_match_error=lock['gap'],s=g['s'],rho=g['rho'],
             early_energy_pct=100*sum(z*z for z in g['round_norms'][:2])/sq,
             max_cumulative_error=max(solve['errors'].values()),max_geometry_error=max(g['fp32_errors'].values()))
    return row,detail,retention


def gate(rows,key):
    positive=sum(r[key]>0 for r in rows)
    effect=mean(r[key] for r in rows)
    vals=[mean(r[key] for r in rows if r['seed']==s) for s in SEEDS]
    stable=effect>0 and positive>=5 and sum(n>0 for n in vals)>=2
    return dict(effect_pp=effect,positive=positive,seed_means=vals,stable=stable)


def main():
    assert read(RECORDS/'complete.json')['points']==9
    stages,flows,retention=[],[],[]
    for seed in SEEDS:
        end=read(RECORDS/f'end_{seed}.json')
        assert end['seed']==seed and end['test_loaded']==0
        assert [x['stage'] for x in end['bases']]==list(range(2,11))
        assert max(end[k] for k in ['qkv_max_abs','history_rel','center_max_abs','scatter_rel'])<=1e-5
        assert max(max(t['max_projector'],t['max_abs_reference']) for t in end['bases'])<=1e-5
        for t in STAGES:
            x=read(RECORDS/f'point_{seed}_{t}.json')
            assert (x['seed'],x['stage'])==(seed,t)
            a,b,c=reduce_point(x)
            stages.append(a)
            flows.extend(b)
            retention.extend(c)
    dump('STAGES.csv',stages)
    dump('FLOWS.csv',flows)
    dump('RETENTION.csv',retention)
    arms=[]
    for split in ('Q','V'):
        for a in ARMS:
            z=[r for r in flows if r['split']==split and r['arm']==a]
            assert len(z)==9
            arms.append(dict(split=split,arm=a,**{k:sum(r[k] for r in z) for k in
                             ['n','JH','HJ','IH','HI','direct','total','within']},
                             **{k:mean(r[k] for r in z) for k in ['direct_pp','total_pp','within_pp']},
                             positive=sum(r['direct']>0 for r in z)))
    dump('ARMS.csv',arms)
    summary={k:gate(stages,k) for k in ['direct_pp','total_pp','FW_minus_X_pp',
                                          'FW_minus_Norm_pp','FW_minus_Cal_pp']}
    primary=summary['direct_pp']
    summary['passes_primary']=(primary['stable'] and primary['effect_pp']>=.2
                               and summary['total_pp']['effect_pp']>=0)
    summary['passes_pairing']=summary['FW_minus_X_pp']['stable']
    summary['beats_both_scale_controls']=all(summary[k]['effect_pp']>0 for k in
                                               ('FW_minus_Norm_pp','FW_minus_Cal_pp'))
    summary['Q_nonempty']=sum(r['Q_JH']>0 for r in stages)
    summary['rho_mean']=mean(r['rho'] for r in stages)
    summary['early_energy_mean_pct']=mean(r['early_energy_pct'] for r in stages)
    summary['retention_V']={k:sum(y[k] for y in retention if y['split']=='V')
                             for k in ('first_JH','first_HJ','FF_H','FF_J','FF_I','FW_recovered','JH')}
    result=json.dumps(summary,indent=2,allow_nan=False)
    (ROOT/'SUMMARY.json').write_text(result+'\n')
    print(result)


if __name__=='__main__':
    main()
