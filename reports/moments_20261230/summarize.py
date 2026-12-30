"""Run the paired path and source-equivalence checks on archived counts."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'records'
REFERENCE=ROOT.parent/'sequence_20261230'/'records'
BASIC=('FF','FW')
MODES=('target','source','scaled','perm','within','client','class','class_direct','shuffle')
AUX=('identity','shift','raw','client_direct','shuffled','newmean')
ARMS=[k+s for k in BASIC for s in ('','_cell',*('_'+q for q in MODES+AUX))]
KEYS=('acc','centered_acc','new_acc','old_acc','old_inside','self_keep','shared_keep',
      'shared_rank_loss','shared_group_loss','common_keep_diff','common_w_diff','forgot','bwt')


def load(p):
    return json.loads(p.read_text())


def dump(file,items):
    with (ROOT/file).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(items)


def pct(x,n):
    return 100*x/n if n else None


def metric(p,a,history):
    t=p['task']
    r=p['rows'][a]
    old=history[-1]['rows']['FF']['hits'] if history else 0
    def per(pt,j):
        n,h=pt['rows'][a]['by_stage'][j]
        return pct(h,n)
    delta=[per(p,j)-per(history[j],j) for j in range(t-1)]
    loss=[max(per(x,j) for x in history[j:])-per(p,j) for j in range(t-1)]
    return dict(seed=p['seed'],task=t,arm=a,
                acc=pct(r['hits'],r['n']),centered_acc=pct(r['centered'],r['n']),
                new_acc=pct(r['new_hits'],r['new_n']),old_acc=pct(r['old_hits'],r['old_n']),
                old_inside=pct(r['old_within'],r['old_n']),self_keep=pct(r['kept'],r['start']),
                shared_keep=pct(r['shared_kept'],old),
                shared_rank_loss=pct(r['shared_lost_rank'],old),
                shared_group_loss=pct(r['shared_lost_cross'],old),
                common_keep_diff=pct(r['common_kept']-r['reference_kept'],r['common']),
                common_w_diff=pct(r['both_kept']-r['peer_kept'],r['common_w']),
                forgot=mean(loss) if loss else None,bwt=mean(delta) if delta else None,
                **{k:v for k,v in r.items() if k!='by_stage'})


def per_path(rows):
    assert [r['task'] for r in rows]==list(range(1,11))
    v={k:mean(r[k] for r in rows[1:]) for k in KEYS}
    v.update(aia10=mean(r['acc'] for r in rows),final=rows[-1]['acc'],final_old=rows[-1]['old_acc'],
             late=mean(r['acc'] for r in rows[-3:]),late_old=mean(r['old_acc'] for r in rows[-3:]),
             final_forgetting=rows[-1]['forgot'],final_bwt=rows[-1]['bwt'])
    return v



def validate(p,previous):
    s,t=p['seed'],p['task']
    assert p['verified'] and not p['test_loaded'] and p['steps']==0
    assert set(p['rows'])==set(ARMS) and t==len(previous)+1
    ref=load(REFERENCE/f'point_{s}_{t}.json')
    assert (ref['seed'],ref['task'])==(s,t)
    for k in ['FF','FW','FF_cell','FW_cell','FW_raw','FW_identity','FW_newmean','FW_shift','FW_shuffled']:
        assert p['rows'][k]==ref['rows'][k]
    assert p['train_total']==ref['train_total'] and p['dev_total']==ref['dev_total']
    if t==1:
        assert not p['fit'] and not p['risk']
        assert all(x==p['rows']['FF'] for x in p['rows'].values())
        return
    assert set(p['fit'])==set(BASIC) and set(p['risk'])==set(ARMS)-set(BASIC)
    for fit in p['fit'].values():
        assert fit['samples']==sum(ref['train_sizes'])
        assert fit['df']==fit['samples']-fit['cell_count']>0
        assert fit['clients']==10 and fit['dim']==20*(t-1)-1 and 0<fit['rank']<=fit['dim']
        assert fit['solve_error']<=1e-7
        if fit['rank']==fit['dim']:
            assert fit['direct_error']<=2e-4 and fit['source_error']<=1e-4
    for a,r in p['rows'].items():
        k=a.split('_')[0]
        m=p['rows'][k]
        assert r['n']==r['old_n']+r['new_n']==p['dev_total']==sum(x[0] for x in r['by_stage'])
        assert r['hits']==r['old_hits']+r['new_hits']==sum(x[1] for x in r['by_stage'])
        assert r['start']==previous[-1]['rows'][a]['hits']
        assert r['kept']+r['fixed']==r['old_hits'] and r['kept']+r['lost']==r['start']
        assert r['shared_kept']+r['shared_recovered']==r['old_hits']
        assert r['shared_kept']+r['shared_lost_rank']+r['shared_lost_cross']==previous[-1]['rows']['FF']['hits']
        assert all(r[x]==m[x] for x in ('new_hits','new_n','cross_old','cross_new','shared_lost_cross'))
        if a==k:
            continue
        z=p['risk'][a]
        peer=p['rows'][k+'_cell']
        assert 0<=z['win']+z['loss']<=z['flip']<=r['old_n']
        assert z['win']-z['loss']==r['old_hits']-peer['old_hits']
        assert z['win_kept']-z['loss_kept']==r['shared_kept']-peer['shared_kept']
        assert 0<z['joint'] and 0<=z['joint_a']<=z['joint'] and 0<=z['joint_b']<=z['joint']
        assert z['error']>=0 and z['uncorrected']>0


def series(points):
    rows=[]
    for j,p in enumerate(points):
        validate(p,points[:j])
        for a in ARMS:
            r=metric(p,a,points[:j])
            z=p['risk'].get(a)
            r.update(risk_ratio=z['error']/z['uncorrected'] if z else None,
                     joint_gap=pct(z['joint_a']-z['joint_b'],z['joint']) if z else None)
            for k in ('flip','win','loss','win_kept','loss_kept'):
                r[k]=z[k] if z else None
            rows.append(r)
    return rows


def path(rows):
    data=per_path(rows)
    data.update(risk_ratio=None,joint_gap=None)
    if rows[1]['risk_ratio'] is not None:
        data.update({k:mean(z[k] for z in rows[1:]) for k in ('risk_ratio','joint_gap')})
    return data


def delta(paths,a,b):
    sub={k:[paths[i][a][k]-paths[i][b][k] for i in range(3)]
         for k in paths[0][a] if None not in (paths[0][a][k],paths[0][b][k])}
    return dict(seeds=sub,mean={k:mean(v) for k,v in sub.items()})


def decide(k,pairs,avg):
    def win(b):return sum(d>0 for d in pairs[b]['seeds']['old_acc'])
    base=k+'_cell'
    d=pairs[base]['mean']
    main=k+'_target'
    return dict(
        old=d['old_acc']>=.10 and win(base)>=2,
        keep=d['shared_keep']>=0 and avg[main]['joint_gap']>=0,
        late=d['late_old']>=-.05 and d['final']>=-.05,
        accuracy=d['acc']>=.05,
        risk=d['risk_ratio']<0,
        prior=all(pairs[k+'_'+q]['mean']['old_acc']>0 for q in ['scaled','perm','source']),
        grouping=all(pairs[k+'_'+q]['mean']['old_acc']>0 for q in ['client','class','class_direct']),
        matching=pairs[k+'_shuffle']['mean']['old_acc']>0)


def main():
    assert load(DATA/'complete.json')['points']==30
    full=[]
    fits=[]
    paths={}
    for i in range(3):
        meta=load(DATA/f'end_{i}.json')
        assert meta['seed']==i and meta['committed']==list(range(10)) and meta['test_loaded']==0
        ps=[load(DATA/f'point_{i}_{t}.json') for t in range(1,11)]
        assert all(p['seed']==i for p in ps) and ps[-1]['train_total']+ps[-1]['dev_total']==24000
        assert (ps[-1]['train_total'],ps[-1]['dev_total'])==(meta['train'],meta['dev'])
        fits.extend(dict(seed=i,task=p['task'],arm=k,**v) for p in ps for k,v in p['fit'].items())
        rows=series(ps)
        full.extend(rows)
        paths[i]={a:path([r for r in rows if r['arm']==a]) for a in ARMS}
    keys=list(paths[0]['FF'])
    avg={a:{k:mean(paths[i][a][k] for i in range(3)) if paths[0][a][k] is not None else None
            for k in keys} for a in ARMS}
    pairs={k:{a:delta(paths,k+'_target',a) for a in ARMS} for k in BASIC}
    checks={k:decide(k,pairs[k],avg) for k in BASIC}
    totals={a:{q:sum(r[q] for r in full if r['task']>1 and r['arm']==a)
               for q in ('win','loss','flip','win_kept','loss_kept')} for a in ARMS if a not in BASIC}
    dump('STAGES.csv',full)
    dump('FIT.csv',fits)
    dump('SEEDS.csv',[dict(seed=i,arm=k,**d) for i,v in paths.items() for k,d in v.items()])
    dump('SUMMARY.csv',[dict(arm=a,**m) for a,m in avg.items()])
    data=dict(decision=checks,mean=avg,paired=pairs,totals=totals,
              estimate_bytes=sum(r['formal_bytes'] for r in fits if r['arm']=='FW'))
    (ROOT/'SUMMARY.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(checks)
    for k in BASIC:
        for arm in ('cell','source','class','client','perm','scaled'):
            d=pairs[k][k+'_'+arm]['mean']
            print(k,arm,*[round(d[q],5) for q in ['acc','old_acc','shared_keep','risk_ratio']])

if __name__=='__main__':
    main()
