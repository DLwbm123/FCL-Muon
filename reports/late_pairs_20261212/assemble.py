"""Audit mixed historical and resumed receipts and report joint prefixes only."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'performance_12h_20261210'
PREFIX = [9,8,8,4,4,4,4,4,4]
CASES = [('cifar','equal'),('cifar','adamw'),('cifar','pilora'),
         ('alpha','equal'),('alpha','adamw'),('partial','equal'),('partial','adamw'),
         ('order','equal'),('order','adamw')]
METRICS = dict(all=('hits','samples'),old=('old_hits','old_n'),new=('new_hits','new_n'),
               old_within=('old_within_hits','old_n'),old_to_new=('old_to_new','old_n'),
               new_to_old=('new_to_old','new_n'))
KEYS = ('samples','hits','old_n','old_hits','new_n','new_hits','old_within_hits','old_to_new','new_to_old')


def load(path):
    return list(csv.DictReader(path.open()))


def write(path,rows):
    if not rows:
        return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def timing(src):
    starts, done, times = {},set(),{}
    for line in (src/'queue.log').read_text().splitlines():
        if not line.startswith(('start ','exit ')):
            continue
        event,t,i,s,code=line.split()
        key=(int(i),int(s))
        if event=='start':
            starts[key]=float(t)
        else:
            times[key]=times.get(key,0)+float(t)-starts.pop(key)
            if int(code)==0:
                done.add(key)
    return {k:v for k,v in times.items() if k in done}


def rates(c):
    r={k+'_pct':100*c[a]/c[b] if c[b] else None for k,(a,b) in METRICS.items()}
    assert c['hits']==c['old_hits']+c['new_hits'] and c['samples']==c['old_n']+c['new_n']
    assert 0<=c['old_hits']<=c['old_within_hits']<=c['old_n']
    assert c['new_hits']+c['new_to_old']<=c['new_n']
    assert c['old_hits']+c['old_to_new']<=c['old_n']
    r['wrong_new_pct']=100*(c['new_n']-c['new_hits']-c['new_to_old'])/c['new_n']
    return r


def extract(src, out):
    prior={(r['condition'],r['arm'],int(r['stage'])):r for r in load(OLD/'PER_STAGE.csv')}
    cost={(r['condition'],r['arm'],int(r['stage'])):r for r in load(OLD/'COST_BY_STAGE.csv')}
    times=timing(src)
    rows, costs = [],[]
    for i,(condition,arm) in enumerate(CASES):
        previous={}
        for t in range(1,11):
            receipt = src/str(i)/f'stage{t:02d}.json'
            if receipt.exists():
                d=json.loads(receipt.read_text())
            elif t<=PREFIX[i] and (src/'history'/str(i)/receipt.name).exists():
                d=json.loads((src/'history'/str(i)/receipt.name).read_text())
            else:
                assert not any((src/str(i)/f'stage{j:02d}.json').exists() for j in range(t+1,11))
                break
            assert (d['condition'],d['arm'],d['stage'],d['seed'])==(condition,arm,t,1 if i<3 else 2)
            c={k:d['counts'][k] for k in KEYS}
            key=(condition,arm,t)
            if t<=PREFIX[i]:
                assert all(c[k]==int(prior[key][k]) for k in KEYS)
                source='shared_T1' if t==1 and i!=2 else 'historical'
            elif (i,t)==(1,9):
                source='resume_round4_after_six'
            elif (i,t)==(2,9):
                source='repeat_from_T8'
            else:
                source='new'
            base=dict(condition=condition,arm=arm,seed=d['seed'],stage=t,source=source)
            rows.append(dict(**base,**c,**rates(c),local_steps=d['local_steps'],visits=d['visits']))
            payload=d['communication']
            if arm=='pilora':
                delta=payload
            else:
                delta={k:n-previous.get(k,0) for k,n in payload.items()}
                assert min(delta.values())>=0 and previous.keys()<=payload.keys()
                previous=payload
            subtotal=sum(delta.values())
            historical=cost[key]['stage_elapsed_seconds'] if key in cost else None
            if key in cost:
                assert subtotal==int(cost[key]['protocol_subtotal_bytes_stage'])
            now = None
            if t>PREFIX[i]:
                now=d['seconds'] if i==2 else times.get((i,t))
            steps=d.get('steps')
            if steps:
                assert steps['n']==d['local_steps'] and steps['matrices']==24*d['local_steps']
            costs.append(dict(**base,train_visits=d['visits'],optimizer_steps=d['local_steps'],
                clients=json.dumps(d.get('roster')),rrs_bytes=delta.get('RRS_compressed_upload'),
                protocol_subtotal_bytes=subtotal,historical_seconds=historical,
                current_seconds=round(now,3) if now is not None else None,
                current_scope=('trainer_stage' if i==2 else 'remaining_process' if (i,t)==(1,9)
                               else 'whole_process') if now is not None else '',
                matrix_steps=steps['matrices'] if steps else None,
                max_norm_error=steps['max_abs'] if steps else None,
                write_ratio=steps['actual_sum']/steps['target_sum'] if steps and steps['target_sum'] else None,
                payload_json=json.dumps(delta,sort_keys=True)))
    write(out/'PER_STAGE.csv',rows)
    write(out/'COST_BY_STAGE.csv',costs)
    return rows,costs


def references(out):
    archive = ROOT.parent/'response_bilateral_20261106/HISTORICAL_T10_TWO_SEED_FINAL.json'
    raw=json.loads(archive.read_text())['stage_comparison']['raw']
    lorm=[]
    for t,r in enumerate(raw,1):
        assert t==r['task']
        a,o,n = [v['lorm']['seed_values']['1'] if v else None for v in
                 (r['overall'],r['old'],r['new'])]
        if t>1:
            assert abs((o*(t-1)+n)/t-a)<1e-7
        lorm.append(dict(stage=t,seed=1,arm='lorm',all_pct=a,old_pct=o,new_pct=n))
    assert len(lorm)==10
    write(out/'CIFAR_LORM.csv',lorm)
    baseline=[]
    for r in load(ROOT.parent/'rrs_spectrum_replication_20261207/PER_STAGE.csv'):
        if r['basis']=='rrs' and r['seed']=='2':
            c={k:int(r[k]) for k in KEYS}
            baseline.append(dict(condition='original',arm=r['arm'],seed=2,stage=int(r['stage']),
                                 source='archived_reference',**c,**rates(c),local_steps=None,visits=None))
    assert len(baseline)==20
    write(out/'ORIGINAL_IR.csv',baseline)
    return lorm,baseline


def comparisons(rows, costs, out):
    timelines={}
    for r in rows:
        timelines.setdefault((r['condition'],r['arm']),{})[r['stage']]=r
    costs={(r['condition'],r['arm'],r['stage']):r for r in costs}
    paired,summary=[],[]
    for condition in ('cifar','original','alpha','partial','order'):
        a,b=[timelines.get((condition,arm),{}) for arm in ('equal','adamw')]
        h=min(len(a),len(b))
        if not h:
            continue
        assert all(a[1][k]==b[1][k] for k in KEYS)
        group=[]
        for t in range(1,h+1):
            x,y=a[t],b[t]
            assert all(x[k]==y[k] for k in ('seed','stage','samples','old_n','new_n','local_steps','visits'))
            if condition!='original':
                cx,cy=[costs[(condition,arm,t)] for arm in ('equal','adamw')]
                assert cx['clients']==cy['clients'] and cx['rrs_bytes']==cy['rrs_bytes']
            d={k+'_pp':x[k+'_pct']-y[k+'_pct'] if x[k+'_pct'] is not None else None
               for k in (*METRICS,'wrong_new')}
            for label in ('old','new'):
                d[label+'_contribution_pp']=100*(x[label+'_hits']-y[label+'_hits'])/x['samples']
            assert abs(d['all_pp']-d['old_contribution_pp']-d['new_contribution_pp'])<1e-9
            assert abs(d['new_pp']+d['new_to_old_pp']+d['wrong_new_pp'])<1e-9
            row=dict(condition=condition,seed=x['seed'],stage=t,**d,
                     old_net_hits=x['old_hits']-y['old_hits'],new_net_hits=x['new_hits']-y['new_hits'],
                     samples=x['samples'],old_n=x['old_n'],new_n=x['new_n'])
            group.append(row)
            paired.append(row)
        windows=[(2,4),(5,10),(2,10),(1,10),(9,10)]
        if h<10:
            windows += [(1,h),(2,h)] + ([(5,h)] if h>=5 else [])
        for lo,hi in dict.fromkeys(windows):
            if hi>h or hi<lo:
                continue
            g=group[lo-1:hi]
            scores={k:mean(r[k] for r in g if r[k] is not None)
                    if any(r[k] is not None for r in g) else None for k in d}
            if lo==1:
                # Old classes do not exist at T1. Keep their rates out of T1-T10 means.
                for k in ('old_pp','old_to_new_pp','old_within_pp'):
                    scores[k]=None
            summary.append(dict(condition=condition,seed=x['seed'],first=lo,last=hi,
                         equal_aia=mean(a[t]['all_pct'] for t in range(lo,hi+1)),
                         adamw_aia=mean(b[t]['all_pct'] for t in range(lo,hi+1)),**scores))
    write(out/'PAIRED.csv',paired)
    write(out/'WINDOWS.csv',summary)
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=ROOT)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows,costs=extract(args.root,args.out)
    lorm,baseline=references(args.out)
    summary=comparisons(rows+baseline,costs,args.out)
    print('receipts',len(rows),'added',sum(c['source'] not in ('historical','shared_T1') for c in costs))
    for s in summary:
        if s['first'] in (2,5) and s['last']>=4:
            print(s['condition'],s['first'],s['last'],*[round(s[x+'_pp'],3) for x in ('all','old','new')])
    for a in ('equal','adamw','pilora','lorm'):
        g=[r for r in rows if r['condition']=='cifar' and r['arm']==a] if a!='lorm' else lorm
        c=[v for v in costs if v['condition']=='cifar' and v['arm']==a]
        if g:
            print(a,len(g),*[round(mean(r['all_pct'] for r in g[i:]),4) for i in (0,1)],
                  *(round(g[-1][k+'_pct'],4) for k in ('all','old','new')),
                  sum(r['optimizer_steps'] for r in c),sum(r['protocol_subtotal_bytes'] for r in c))


if __name__=='__main__':
    main()
