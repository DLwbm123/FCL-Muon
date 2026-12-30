"""Aggregate only the frozen experiment's count files, no ML dependencies."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'records'
BASES=('FF','FW','G150','G200','X1')
MODES=('identity','shift','raw','client','shuffled','newmean','parallel')
ORDER=[*BASES,*(a+'_cell' for a in BASES),*('FW_'+k for k in MODES)]
CAND='FW_cell'
PAIRS=('FF','FW','FW_raw','FW_identity','FW_shift','FW_shuffled','FW_newmean','FF_cell','G150_cell','G200_cell','X1_cell')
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


def validate(p,prev):
    seed,t=p['seed'],p['task']
    assert p['verified'] and p['test_loaded']==0
    assert p['visits']==25*sum(p['train_sizes']) and p['rrs_bytes']>0
    assert len(p['train_sizes'])==len(p['dev_sizes'])==10
    assert max(p['normal_error'],p['geometry_error'])<=1e-5
    assert t==len(prev)+1 and set(p['rows'])==set(ORDER)
    if t>1:
        assert set(p['fit'])==set(BASES)
        for m in p['fit'].values():
            assert m['presamples']==sum(p['train_sizes']) and m['normal_error']<=1e-4
            assert m['clients']==10 and m['residual_df']>0 and m['width']==20*(t-1)
    else:
        assert not p['fit'] and all(r==p['rows']['FF'] for r in p['rows'].values())
    for a,r in p['rows'].items():
        assert r['n']==p['dev_total']==r['new_n']+r['old_n']==sum(z[0] for z in r['by_stage'])
        assert r['hits']==r['old_hits']+r['new_hits']==sum(z[1] for z in r['by_stage'])
        assert r['by_stage'][-1]==[r['new_n'],r['new_hits']] and r['new_n']==sum(p['dev_sizes'])
        assert r['hits']-p['rows']['FF']['hits']==r['won']-r['ceded']
        assert r['kept']+r['fixed']==r['old_hits'] and r['kept']+r['lost']==r['start']
        assert 0<=r['old_hits']<=r['old_within']<=r['old_n']
        assert 0<=r['new_hits']<=r['new_within']<=r['new_n']
        assert 0<=r['both_kept']<=r['common_w'] and 0<=r['peer_kept']<=r['common_w']
        assert 0<=r['common_kept']<=r['common'] and 0<=r['reference_kept']<=r['common']
        start=prev[-1]['rows']['FF']['hits'] if prev else 0
        assert r['shared_kept']+r['shared_lost_rank']+r['shared_lost_cross']==start
        assert r['shared_kept']+r['shared_recovered']==r['old_hits']
        if t>1:
            assert r['start']==prev[-1]['rows'][a]['hits'] and r['old_n']==prev[-1]['rows'][a]['n']
            assert [z[0] for z in r['by_stage'][:-1]]==[z[0] for z in prev[-1]['rows'][a]['by_stage']]
        b=p['rows'][a.split('_')[0]]
        assert all(r[k]==b[k] for k in ('new_hits','cross_new','cross_old','shared_lost_cross'))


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


def seq(items):
    rows=[]
    for i,p in enumerate(items):
        validate(p,items[:i])
        for a in ORDER:
            rows.append(metric(p,a,items[:i]))
    return rows


def analyze(points):
    full=[]
    byseed={}
    for i in range(3):
        items=[p for p in points if p['seed']==i]
        rows=seq(items)
        assert items[-1]['train_total']+items[-1]['dev_total']==24000
        assert sum(p['visits'] for p in items)==25*items[-1]['train_total']
        full.extend(rows)
        byseed[i]={a:per_path([r for r in rows if r['arm']==a]) for a in ORDER}
    dump('STAGES.csv',full)
    dump('FIT.csv',[dict(seed=p['seed'],task=p['task'],arm=k,**v) for p in points for k,v in p['fit'].items()])
    dump('SEEDS.csv',[dict(seed=s,arm=a,**z) for s,d in byseed.items() for a,z in d.items()])
    fields=list(byseed[0]['FF'])
    avg={a:{k:mean(byseed[i][a][k] for i in range(3)) for k in fields} for a in ORDER}
    dump('SUMMARY.csv',[dict(arm=k,**v) for k,v in avg.items()])
    def gaps(a,b):
        ds={k:[byseed[i][a][k]-byseed[i][b][k] for i in range(3)] for k in fields}
        return dict(seeds=ds,mean={k:mean(v) for k,v in ds.items()})
    pairs={k:gaps(CAND,k) for k in PAIRS}
    for k in ('FF','FW','G150','G200','X1'):
        pairs[k+'_own']=gaps(k+'_cell',k)
    return avg,pairs


def main():
    assert load(DATA/'complete.json')['points']==30
    for i in range(3):
        m=load(DATA/f'end_{i}.json')
        assert m['test_loaded']==0 and i==m['seed'] and m['committed']==list(range(10))
        assert m['train']+m['dev']==24000 and m['visits']==m['train']*25
    ps=[load(DATA/f'point_{s}_{t}.json') for s in range(3) for t in range(1,11)]
    assert [(p['seed'],p['task']) for p in ps]==[(s,t) for s in range(3) for t in range(1,11)]
    avg,pairs=analyze(ps)
    gate=decide(avg,pairs)
    report=dict(decision=gate,mean=avg,paired=pairs,visits=sum(p['visits'] for p in ps),
                rrs_bytes=sum(p['rrs_bytes'] for p in ps),trial_bytes=sum(p['fit']['FW']['formal_bytes'] for p in ps if p['task']>1))
    (ROOT/'SUMMARY.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(gate)
    for k in PAIRS:
        print(k,*[round(pairs[k]['mean'][u],4) for u in ('acc','old_acc','new_acc','shared_keep','late_old','final')])


def decide(avg,pairs):
    f=pairs['FF']['mean']
    w=pairs['FW']['mean']
    raw=pairs['FW_raw']['mean']
    def wins(k,m):
        return sum(v>0 for v in pairs[k]['seeds'][m])
    practical=dict(aia=f['acc']>=.15,seeds=wins('FF','acc')>=2,acquisition=f['new_acc']>=.40,
                   old=f['old_acc']>=-.05,late=f['late_old']>=-.10,final=f['final']>=-.10)
    paired=dict(old=w['old_acc']>=.15,shared=w['shared_keep']>=.20,
                old_seeds=wins('FW','old_acc')>=2,mutual=avg[CAND]['common_w_diff']>0)
    local=dict(raw=raw['old_acc']>=.05,raw_seeds=wins('FW_raw','old_acc')>=2,
               identity=pairs['FW_identity']['mean']['old_acc']>0,
               shuffled=pairs['FW_shuffled']['mean']['old_acc']>0)
    specific={k:pairs[k]['mean']['acc']>0 for k in ['FF_cell','G150_cell','G200_cell','X1_cell']}
    return dict(practical=practical,paired=paired,local=local,specific=specific,
                advance=all(practical.values()) and all(paired.values()),
                client_support=all(local.values()),endpoint_support=all(specific.values()))


if __name__=='__main__':
    main()
