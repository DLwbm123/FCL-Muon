"""Verify and reduce all three fixed tests. No model or private data required."""
from pathlib import Path
import csv
import json
from statistics import mean

ARMS = ('F','W','X1','X2','X3','X4')
CODES = [i+j for i in 'HJI' for j in 'HJI']
STAGES = (3,6,8)
ROOT = Path(__file__).resolve().parent
INPUT = ROOT/'records'


def dump(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def reduce_point(doc):
    seed,t=doc['seed'],doc['stage']
    fit=sum(doc['sizes']['P'])
    assert doc['visits']==fit*25
    assert len({tuple(x['permutation']) for x in doc['solver'].values()})==5
    assert doc['solver']['W']['permutation']==list(range(10))
    for x in ARMS[2:]:
        perm=doc['solver'][x]['permutation']
        assert sorted(perm)==list(range(10)) and all(i!=j for i,j in enumerate(perm))
    detail=[]
    for split in ['Q','V']:
        arms=doc['flows'][split]
        assert set(arms)==set(ARMS)
        for arm in ARMS:
            f=arms[arm]
            n=f['n']
            sizes=doc['sizes'][split]
            assert n==sum(sizes)==sum(f[k] for k in CODES)
            assert len(sizes)==len(f['by_client'])==10
            for part,size in zip(f['by_client'],sizes):
                assert sum(part.values())==size
            for k in CODES:
                assert sum(x[k] for x in f['by_client'])==f[k]
            for letter in 'HJI':
                assert sum(f[letter+j] for j in 'HJI')==arms['F'][letter*2]
            net=f['JH']-f['HJ']
            all_net=net+f['IH']-f['HI']
            detail.append(dict(seed=seed,stage=t,split=split,arm=arm,fit=fit,n=n,
                               **{k:f[k] for k in CODES},competition=net,total=all_net,
                               competition_pp=100*net/n,total_pp=100*all_net/n))
    def rate(arm):
        a=doc['flows']['V'][arm]
        return 100*(a['JH']-a['HJ'])/a['n']
    x=mean(map(rate,ARMS[2:]))
    v=doc['flows']['V']['W']
    for arm,d in doc['gate'].items():
        assert d['U']==doc['flows']['Q'][arm]['JH']==d['yes']+d['maybe']+d['no']
        assert 0<=d['shared_fixed_cap']<=d['yes']+d['maybe']<=d['cap']<=d['U']
        assert d['shared_slack']<=0
    w=doc['gate']['W']
    step=doc['solver']['W']['step_F']
    row=dict(seed=seed,stage=t,nQ=sum(doc['sizes']['Q']),**w,
             nV=v['n'],JH=v['JH'],HJ=v['HJ'],W_pp=rate('W'),X_pp=x,W_minus_X_pp=rate('W')-x,
             W_norm_ratio=doc['solver']['W']['step_W']/step,
             X_norm_ratio=mean(doc['solver'][a]['step_W']/step for a in ARMS[2:]))
    return row,detail


def criterion(rows,key):
    vals=[r[key] for r in rows]
    seeds=[mean(r[key] for r in rows if r['seed']==s) for s in range(3)]
    wins=sum(x>0 for x in vals)
    return dict(mean_pp=mean(vals),positive=wins,seed_means=seeds,
                stable=mean(vals)>0 and wins>=5 and sum(x>0 for x in seeds)>=2)


def main():
    def read(name):
        return json.loads((INPUT/name).read_text())
    assert read('complete.json')['points']==9
    rows,detail,solvers=[],[],[]
    for seed in range(3):
        audit=read(f'end_{seed}.json')
        assert audit['seed']==seed and audit['test_loaded']==0
        assert max(audit[k] for k in ['qkv_max_abs','history_rel','center_max_abs','scatter_rel'])<=1e-5
        assert [r['stage'] for r in audit['bases']]==list(range(2,11))
        for t in STAGES:
            doc=read(f'point_{seed}_{t}.json')
            assert (doc['seed'],doc['stage'])==(seed,t)
            row,data=reduce_point(doc)
            solvers.append(doc["solver"]["W"])
            rows.append(row)
            detail.extend(data)
    dump('STAGES.csv',rows)
    dump('FLOWS.csv',detail)
    zero=sum(r['yes']+r['maybe']==0 for r in rows)
    geometry={k:sum(r[k] for r in rows) for k in ['nQ','U','cap','yes','maybe','no','shared_fixed_cap']}
    geometry.update(empty_U=sum(r['U']==0 for r in rows),zero_upper=zero,discard=zero>=5)
    out=dict(signal=criterion(rows,'W_pp'),geometry=geometry,pairing=criterion(rows,'W_minus_X_pp'))
    out["mechanism"] = dict(
        mean_reduction=mean(1-x["loss_W"]/x["loss_F"] for x in solvers),
        mean_norm_ratio=mean(x["step_W"]/x["step_F"] for x in solvers),
        mean_history_ratio=mean(x["history_W"]/x["history_F"] for x in solvers),
        max_residual=max(x["max_residual"] for x in solvers))
    for split in ["Q","V"]:
        x=[r for r in detail if r["split"]==split and r["arm"]=="W"]
        out[split]=dict(images=sum(a["n"] for a in x),
                        J=sum(a["JJ"]+a["JI"]+a["JH"] for a in x),
                        net_pp=mean(a["total_pp"] for a in x),
                        **{k:sum(a[k] for a in x) for k in CODES})
    print(json.dumps(out,indent=2))
    (ROOT/'SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
