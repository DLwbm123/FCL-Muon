"""Recompute paired scores and drift diagnostics from period counts with the standard library."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'records'
BRANCHES=('FF','KD')
ARMS=('Base','Cross','Direct','Offset','Within','Residual','BaseTrace','WithinTrace','Budget','CrossResidual','CrossBudget')
CENTERS=('Chain','Cross','Direct','Offset')


def named(branch,mode):
    return branch if mode=='Base' else branch+'_'+mode


ORDER=tuple(named(k,a) for k in BRANCHES for a in ARMS)
SEED = 0


def load(path):
    return json.loads(path.read_text())


def dump(path, records):
    with (ROOT/path).open('w',newline='') as handle:
        out = csv.DictWriter(handle,fieldnames=list(records[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(records)


def pct(h,n):
    return 100*h/n if n else None


def validate(p, prev):
    t=p['task']
    assert t==len(prev)+1 and p['seed']==0 and p['verified'] and p['steps']==p['test_loaded']==0
    assert set(p['rows'])==set(ORDER)
    if t==1:
        assert all(x==p['rows']['FF'] for x in p['rows'].values())
    for k in BRANCHES:
        f=p['fit'][k]
        assert f['factor_bytes']==3538944
        assert len(p['ages'][k])==4*(t-1)
        if t==1:
            continue
        assert f['chain_error']<1e-8 and f['past_pairs']==t-2
        assert f['residual_error']<1e-5
        assert f['count']==prev[-1]['train_total']
        assert f['extra_passes']==(p['train_total']-prev[-1]['train_total'])*(t-2)
        assert f['cross_bytes']==(t-2)*10*(8+4*(64+768+2080+768*64))
        for v in ['BaseTrace','WithinTrace','Budget','CrossBudget']:
            assert abs((1+f['trace_gaps'][v])*f['scales'][v]-1)<1e-8
        assert abs(f['ignored_cross']-f['unchecked_error'])<1e-5
        for mode in CENTERS:
            items=[x for x in p['ages'][k] if x['mode']==mode]
            assert [(x['cohort'],x['age']) for x in items]==[(s,t-s) for s in range(1,t)]
            assert all(x['paired']>=0 and x['training']>=0 for x in items)
        if t<=2:
            for mode in ('Cross','Offset','Direct'):
                a=p['rows'][named(k,mode)]
                assert all(a[q]==p['rows'][k][q] for q in ('hits','old_hits','new_hits'))
    for method,r in p['rows'].items():
        assert r['n']==p['dev_total']==sum(x[0] for x in r['by_stage'])==r['new_n']+r['old_n']
        assert r['hits']==sum(x[1] for x in r['by_stage'])==r['new_hits']+r['old_hits']
        assert r['by_stage'][-1]==[r['new_n'],r['new_hits']] and r['new_n']==p['dev_total']-(prev[-1]['dev_total'] if prev else 0)
        assert len(r['by_stage'])==t
        assert r['hits']-p['rows']['FF']['hits']==r['won']-r['ceded']
        assert r['kept']+r['fixed']==r['old_hits'] and r['kept']+r['lost']==r['start']
        assert r['shared_kept']+r['shared_recovered']==r['old_hits']
        n=prev[-1]['rows']['FF']['hits'] if prev else 0
        assert r['shared_kept']+r['shared_lost_cross']+r['shared_lost_rank']==n
        assert 0<=r['old_hits']<=r['old_within']<=r['old_n']
        assert 0<=r['new_hits']<=r['new_within']<=r['new_n']
        assert r['cross_old']+r['old_hits']<=r['old_n']
        assert r['cross_new']+r['new_hits']<=r['new_n']
        if prev:
            prior=prev[-1]['rows'][method]
            assert r['old_n']==prior['n'] and r['start']==prior['hits']
            assert [x[0] for x in r['by_stage'][:-1]]==[x[0] for x in prior['by_stage']]


def rate(p, arm, history):
    t=p['task']
    r=p['rows'][arm]
    old=history[-1]['rows']['FF']['hits'] if history else 0

    def score(period,j):
        n,h=period['rows'][arm]['by_stage'][j]
        return pct(h,n)

    change=[score(p,j)-score(history[j],j) for j in range(t-1)]
    forget=[max(score(x,j) for x in history[j:])-score(p,j) for j in range(t-1)]
    return dict(seed=p['seed'],task=t,arm=arm,acc=pct(r['hits'],r['n']),
                centered_acc=pct(r['centered'],r['n']),old_acc=pct(r['old_hits'],r['old_n']),
                new_acc=pct(r['new_hits'],r['new_n']),old_inside=pct(r['old_within'],r['old_n']),
                new_inside=pct(r['new_within'],r['new_n']),old_to_new=pct(r['cross_old'],r['old_n']),
                new_to_old=pct(r['cross_new'],r['new_n']),new_nongroup=pct(r['new_within']-r['new_hits'],r['new_n']),
                old_nongroup=pct(r['old_within']-r['old_hits'],r['old_n']),
                shared_keep=pct(r['shared_kept'],old),self_keep=pct(r['kept'],r['start']),
                shared_rank_loss=pct(r['shared_lost_rank'],old),shared_group_loss=pct(r['shared_lost_cross'],old),
                common_keep_diff=pct(r['common_kept']-r['reference_kept'],r['common']),
                bwt=mean(change) if change else None,forgot=mean(forget) if forget else None,
                **{k:v for k,v in r.items() if k!='by_stage'})


def overview(traj):
    assert [z['task'] for z in traj]==list(range(1,11))
    names=list(traj[0])
    fields=names[names.index('acc'):names.index('n')]
    summary={k:mean(z[k] for z in traj[1:]) for k in fields}
    summary.update(aia10=mean(z['acc'] for z in traj),final=traj[-1]['acc'],final_old=traj[-1]['old_acc'],
                   late_old=mean(z['old_acc'] for z in traj[-3:]),late=mean(z['acc'] for z in traj[-3:]),
                   final_forgetting=traj[-1]['forgot'],final_bwt=traj[-1]['bwt'])
    return summary


def main():
    assert load(DATA/'complete.json')['points']==10
    end=load(DATA/'end_0.json')
    assert end['test_loaded']==end['steps']==0 and end['committed']==list(range(10))
    ps=[load(DATA/f'point_0_{t}.json') for t in range(1,11)]
    assert end['train']==ps[-1]['train_total']==19330 and end['dev']==ps[-1]['dev_total']==4670
    metrics,ages,fits=[],[],[]
    for i,p in enumerate(ps):
        validate(p,ps[:i])
        metrics.extend(rate(p,a,ps[:i]) for a in ORDER)
        if i:
            for k in BRANCHES:
                f=p['fit'][k]
                flat={key:z for key,z in f.items() if not isinstance(z,dict)}
                for key in ['scales','trace_gaps']:
                    flat.update({key+'_'+u:z for u,z in f[key].items()})
                fits.append(dict(task=i+1,arm=k,**flat))
                ages.extend(dict(task=i+1,arm=k,**v) for v in p['ages'][k])
    scores={a:overview([z for z in metrics if z['arm']==a]) for a in ORDER}
    dump('STAGES.csv',metrics)
    dump('SUMMARY.csv',[dict(arm=k,**v) for k,v in scores.items()])
    dump('FIT.csv',fits)
    dump('AGE.csv',ages)
    errors={}
    gate={}
    costs={}
    paired={}
    for branch in BRANCHES:
        def gap(a,b):
            x,y=scores[named(branch,a)],scores[named(branch,b)]
            return {k:v-y[k] for k,v in x.items()}

        def change(a,b):
            vals=gap(a,b)
            return vals['acc']>0 and vals['old_acc']>0 and vals['new_acc']>=-.30

        errors[branch]={}
        for cat in ('Chain','Cross','Direct','Offset'):
            arr=[w for w in ages if w['arm']==branch and w['mode']==cat]
            assert len(arr)==45
            far=[w for w in arr if w['age']>=4]
            assert len(far)==21
            errors[branch][cat]={prefix+key:mean(v[key] for v in sub)
                             for prefix,sub in [('far_',far),('all_',arr)] for key in ('training','paired')}
        e=errors[branch]
        diff=gap('Cross','Base')
        ratio=1-e['Cross']['far_paired']/e['Chain']['far_paired']
        cross=dict(far=ratio>=.1,aia=diff['acc']>=.1,old=diff['old_acc']>=.1,
                   new=diff['new_acc']>=-.30,late=diff['late_old']>=0,final=diff['final']>=0)
        specific=all(gap('Cross',a)['acc']>0 and e['Cross']['far_paired']<e[a]['far_paired']
                     for a in ('Direct','Offset'))
        projection={x:change(x,base) and change(x,'Base') for x,base in (
                     ('BaseTrace','Base'),('WithinTrace','Within'),('Budget','Residual'),('CrossBudget','CrossResidual'))}
        gate[branch]=dict(cross=cross,far_decrease=ratio,criteria=all(cross.values()),specific=specific,
                          residual=change('Residual','Base') and change('Residual','Within'),
                          projection=projection)
        paired[branch]={a:gap(a,'Base') for a in ARMS if a!='Base'}
        costs[branch]={k:sum(t[k] for t in fits if t['arm']==branch)
                       for k in ('cross_bytes','within_bytes','extra_passes','past_pairs')}
        costs[branch]['factors']=sum(p['fit'][branch]['factor_bytes'] for p in ps)
        assert costs[branch]['past_pairs']==36
        print(branch,'AIA change',round(diff['acc'],4),'far relative decrease',round(ratio,4),gate[branch])
    interaction={k:v-paired['FF']['Cross'][k] for k,v in paired['KD']['Cross'].items()}
    result=dict(seed=0,mean=scores,paired=paired,decision=gate,errors=errors,interaction=interaction,costs=costs)
    (ROOT/'SUMMARY.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
