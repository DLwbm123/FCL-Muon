"""Recompute paired scores and drift diagnostics from period counts with the standard library."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'records'
ORDER = ('FF','KD','Freeze','FF_cell','KD_cell')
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
    t = p['task']
    assert t == len(prev)+1 and p['verified'] and p['matched'] and not p['test_loaded']
    assert p['seed']==SEED and len(p['train_sizes'])==len(p['dev_sizes'])==10
    assert set(p['rows'])==set(ORDER) and p['rrs_bytes']==120*199724
    assert sum(p['train_sizes'])+(prev[-1]['train_total'] if prev else 0)==p['train_total']
    if t == 1:
        assert p['training'] is None and all(row==p['rows']['FF'] for row in p['rows'].values())
    else:
        s=p['training']
        assert s['coefficient']==1 and s['frozen'] and s['first']<=1e-8
        assert len(s['rounds'])==5 and s['round_error']<=1e-5
        assert s['teacher_visits']==25*sum(p['train_sizes'])==sum(v['seen'] for v in s['rounds'])
        assert s['optimizer_steps']==25*sum((x+15)//16 for x in p['train_sizes'])
        assert s['optimizer_steps']==sum(v['steps'] for v in s['rounds'])
        assert all(0<q['squared_distance']<=4 and q['cross_entropy']>=0 for q in s['rounds'])
    for method,r in p['rows'].items():
        assert r['n']==p['dev_total']==sum(x[0] for x in r['by_stage'])==r['new_n']+r['old_n']
        assert r['hits']==sum(x[1] for x in r['by_stage'])==r['new_hits']+r['old_hits']
        assert r['by_stage'][-1]==[r['new_n'],r['new_hits']] and r['new_n']==sum(p['dev_sizes'])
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
        if method.endswith('_cell'):
            native=p['rows'][method.split('_')[0]]
            assert all(native[k]==r[k] for k in ('cross_old','cross_new','new_hits','shared_lost_cross'))
    for key in ('FF','KD'):
        v=p['diagnostics'][key]
        assert 0<=v['train_feature']<=4
        q=v['evaluation']
        if not prev:
            assert q is None
            continue
        assert len(q['by_age'])==t-1
        for j,v in enumerate(q['by_age'],1):
            assert v['age']==t-j and v['cohort']==j
            assert all(math.isfinite(x) and x>=0 for x in v.values())
        for name,k in [('carry','old_carry'),('static','old_static'),('step','old_step'),('last','old_center')]:
            assert math.isclose(mean(v[name] for v in q['by_age']),q[k],abs_tol=1e-10)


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
    end=load(DATA/f'end_{SEED}.json')
    assert end['test_loaded']==0 and end['committed']==list(range(10))
    ps=[load(DATA/f'point_{SEED}_{t}.json') for t in range(1,11)]
    assert end['train']==ps[-1]['train_total']==19330 and end['dev']==ps[-1]['dev_total']==4670
    assert end['teacher_visits']==sum(p['training']['teacher_visits'] for p in ps[1:])
    assert end['steps']==sum(p['training']['optimizer_steps'] for p in ps[1:])
    metrics=[]
    diagnosis=[]
    ages=[]
    rounds=[]
    for i,p in enumerate(ps):
        validate(p,ps[:i])
        metrics.extend(rate(p,a,ps[:i]) for a in ORDER)
        if i:
            rounds.extend(dict(task=i+1,**v) for v in p['training']['rounds'])
            for branch,r in p['diagnostics'].items():
                q=r['evaluation']
                diagnosis.append(dict(task=i+1,arm=branch,train_feature=r['train_feature'],
                                      **{k:v for k,v in q.items() if k!='by_age'}))
                ages.extend(dict(task=i+1,arm=branch,**v) for v in q['by_age'])
    summary={a:overview([z for z in metrics if z['arm']==a]) for a in ORDER}
    dump('STAGES.csv',metrics)
    dump('SUMMARY.csv',[dict(arm=k,**v) for k,v in summary.items()])
    dump('DRIFT.csv',diagnosis)
    dump('AGE.csv',ages)
    dump('TRAIN.csv',rounds)

    def gap(a,b):
        return {k:x-summary[b][k] for k,x in summary[a].items()}

    paired={f'{a}-{b}':gap(a,b) for a,b in [('KD','FF'),('KD','Freeze'),('Freeze','FF'),
             ('FF_cell','FF'),('KD_cell','KD'),('KD_cell','FF_cell')]}
    d=paired['KD-FF']
    gate=dict(aia=d['acc']>=.15,old=d['old_acc']>=.15,new=d['new_acc']>=-.30,
              late=d['late_old']>=-.10,terminal=d['final']>=-.10,freeze=paired['KD-Freeze']['acc']>0)
    gate['advance']=all(gate.values())
    data=dict(seed=SEED,mean=summary,paired=paired,decision=gate,
              visits=end['teacher_visits'],steps=end['steps'],rrs_bytes=sum(p['rrs_bytes'] for p in ps))
    (ROOT/'SUMMARY.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(gate)
    for a,v in paired.items():
        print(a,*[round(v[k],4) for k in ('acc','old_acc','new_acc','shared_keep','late_old','final')])


if __name__=='__main__':
    main()
