"""Post hoc audit of recorded local losses. No changes to training or decision rules."""
import csv
import json
import os
from pathlib import Path
from statistics import mean

from safety import ROOT, guard


def extract(directory,seed,task_count):
    seen={}
    with (directory/'events.jsonl').open() as f:
        for line in f:
            if '"kind": "client"' not in line:
                continue
            r=json.loads(line)
            t=r['task']+1
            if t<2 or t>task_count:
                continue
            key=t,r['round']+1,r['client']
            assert key not in seen
            seen[key]=r
    assert len(seen)==(task_count-1)*50
    return seen


def summarize(seed):
    training=ROOT/str(10+seed)
    archive=Path(os.environ[f'PATH{seed+2}'])
    total=1+len(list(training.glob('stage??.json')))
    assert 2<=total<=10
    sources=[extract(d,seed,total) for d in (archive,training)]
    base=Path(os.environ[f'BASE{seed}'])/'src'
    manifest_name=json.loads((base/'reports/FROZEN_PROTOCOL.json').read_text()).get('manifest_name','seed0.json')
    groups=json.loads((base/'manifests'/manifest_name).read_text())['partitions']['train']
    out=[]
    for t in range(2,total+1):
        order=sorted(range(10),key=lambda k:(len(groups[t-1][k]),k))
        for key in ((t,r,k) for r in range(1,6) for k in order):
            x,y=[d[key] for d in sources]
            assert x['N']==len(groups[t-1][key[-1]]) and x['visited']==5*x['N']
            assert all(x[j]==y[j] for j in ('task','round','client','N','visited','steps','lr_last'))
        for arm,source in zip(('equal','shared'),sources,strict=True):
            for tag,clients in [('all',order),('small',order[:5]),('large',order[5:])]:
                for r in range(1,6):
                    records=[source[t,r,k] for k in clients]
                    samples=sum(d['N'] for d in records)
                    loss=sum(d['N']*d['loss'] for d in records)/samples
                    out.append(dict(seed=seed,stage=t,arm=arm,group=tag,round=r,clients=len(clients),
                                    samples=samples,steps=sum(d['steps'] for d in records),
                                    weighted_loss=loss,client_mean_loss=mean(d['loss'] for d in records)))
    return out


def main():
    guard()
    rows=summarize(int(os.environ['RUN_SEED']))
    path=ROOT/('rounds_'+os.environ['RUN_SEED']+'.csv')
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    os.replace(path.with_suffix('.tmp'),path)
    for a in ('equal','shared'):
        for g in ('all','small','large'):
            sub=[v for v in rows if v['arm']==a and v['group']==g]
            by_round=[mean(v['weighted_loss'] for v in sub if v['round']==r) for r in range(1,6)]
            print(a,g,*[round(v,4) for v in by_round])
    print('complete',len(rows),guard())


if __name__=='__main__':
    main()
