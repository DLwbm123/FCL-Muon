"""Predeclared attribution to the training intervention with readout held fixed."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from aggregate import RATE, save

ROOT=Path(__file__).resolve().parent


def records(path):
    with path.open() as f:
        return {(int(r['stage']),r['head']):r for r in csv.DictReader(f)}


def compare(src,dest):
    rows, stages, summary, costs = [],[],[],[]
    for s in (0,1,2):
        lane=src/str(10+s)
        if not (lane/'prefix.csv').exists():
            continue
        a=records(lane/'prefix.csv')
        b=records(src/f'table_{s+2}.csv')
        h=max(t for t,_ in a)
        assert 1<h<=10 and len(a)==2*h and len(b)==20
        for t in range(1,h+1):
            if t>1:
                receipt=json.loads((lane/f'stage{t:02}.json').read_text())
                assert (receipt['seed'],receipt['stage'])==(s,t)
                step=receipt['steps']
                assert step['n']==receipt['optimizer_steps'] and step['matrices']==24*step['n']
                extra=receipt['extra']
                assert extra['class_sums_upload']==10*20*(8+768*4)
                assert extra['frame_download']==10*4*(768*768+768+20*(t-1)*768)
                comm=receipt['communication']
                costs.append(dict(seed=s,stage=t,visits=receipt['visits'],steps=step['n'],
                        matrices=step['matrices'],rank_per_active=step['rank_sum']/step['positive'],
                        max_write_error=step['max_abs'],step_ratio=step['actual_sum']/step['target_sum'],
                        task_net=receipt['task_net'],**extra,cumulative_rrs_bytes=comm['RRS_compressed_upload'],
                        cumulative_subtotal_bytes=sum(comm.values())))
            for mode in ('lda','angle'):
                x,y=a[t,mode],b[t,mode]
                assert x['arm']=='shared' and y['arm']=='equal'
                assert all(x[k]==y[k] for k in ('dataset','seed','stage','samples','old_n','new_n'))
                assert int(x['old_hits'])+int(x['new_hits'])==int(x['hits'])
                if t==1:
                    assert x['hits']==y['hits']
                rows.append(x)
                def pct(r,n,d):
                    return int(r[n])*100/int(r[d])
                diff={}
                for k,den in RATE.items():
                    num='hits' if k=='all' else k if '_to_' in k else k+'_hits'
                    if t>1 or int(x[den]):
                        diff[k+'_pp']=pct(x,num,den)-pct(y,num,den)
                    else:
                        diff[k+'_pp']=None
                stages.append(dict(seed=s,stage=t,head=mode,
                              trained_pct=pct(x,'hits','samples'),prior_pct=pct(y,'hits','samples'),**diff))
        for mode in ('lda','angle'):
            q=[r for r in stages if r['seed']==s and r['head']==mode]
            delta={k:mean(r[k] for r in q[1:]) for k in diff}
            summary.append(dict(seed=s,head=mode,last=h,
                    post_t1_trained=mean(r['trained_pct'] for r in q[1:]),
                    post_t1_prior=mean(r['prior_pct'] for r in q[1:]),**delta,
                    from_t1_pp=mean(r['all_pp'] for r in q),endpoint_pp=q[-1]['all_pp'],
                    endpoint_old_pp=q[-1]['old_pp'],endpoint_new_pp=q[-1]['new_pp']))
    if not rows:
        raise ValueError('No completed post-T1 training stage')
    dest.mkdir(exist_ok=True,parents=True)
    for name,table in [('STAGES',rows),('DELTAS',stages),('SUMMARY',summary),('COST',costs)]:
        save(dest/f'TRAIN_{name}.csv',table)
    def evaluate(ss):
        chosen=[r for r in summary if r['seed'] in ss and r['last']==10]
        if len(chosen)!=2*len(ss):
            return None
        main=[r for r in chosen if r['head']=='angle']
        av={k:mean(r[k] for r in main) for k in ('all_pp','old_pp','new_pp')}
        check=mean(r['all_pp'] for r in chosen if r['head']=='lda')
        passed=(min(r['all_pp'] for r in main)>0 and av['all_pp']>=.15 and
                av['old_pp']>=-.05 and av['new_pp']>0 and check>=0)
        return dict(**av,lda_pp=check,passed=passed)
    gate=dict(seed0=evaluate([0]),three=evaluate([0,1,2]))
    (dest/'TRAIN_GATE.json').write_text(json.dumps(gate,indent=2)+'\n')
    for c in summary:
        print(c['seed'],c['head'],c['last'],*(round(c[k],4) for k in
                                             ('post_t1_trained','post_t1_prior','all_pp','old_pp','new_pp')))
    print(gate)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=ROOT)
    args=p.parse_args()
    compare(args.root,args.out)
