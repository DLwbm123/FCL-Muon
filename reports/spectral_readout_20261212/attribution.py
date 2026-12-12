"""Summarize the frozen, evaluation-only endpoint and the two training logs."""
import csv
from pathlib import Path
from statistics import mean

from aggregate import save

root=Path(__file__).resolve().parent


def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))


def margins():
    source=read('ENDPOINT.csv')
    assert len(source)==16
    out=[]
    for arm in ('equal','shared'):
        for head in ('lda','angle'):
            g=[r for r in source if r['arm']==arm and r['head']==head]
            assert len(g)==4
            for metric in ('all_pct','old_pct','new_pct'):
                cells={(r['center']=='fresh',r['scatter']=='fresh'):float(r[metric]) for r in g}
                a,b,c,d=[cells[x] for x in ((0,0),(1,0),(0,1),(1,1))]
                mc=.5*((b-a)+(d-c))
                sc=.5*((c-a)+(d-b))
                assert abs(mc+sc-(d-a))<1e-9
                out.append(dict(arm=arm,head=head,metric=metric,original=a,fresh_centers=b,fresh_scatter=c,
                                both=d,total_pp=d-a,center_contribution_pp=mc,scatter_contribution_pp=sc,
                                interaction_pp=d-b-c+a))
                print(arm,head,metric,*[round(v,4) for v in (a,b,c,d,d-a,mc,sc)])
    save(root/'ENDPOINT_SPLIT.csv',out)


def rounds():
    z=read('TRAIN_ROUNDS.csv')
    assert len(z)==270
    out=[]
    for arm in ('equal','shared'):
        for g in ('all','small','large'):
            group=[r for r in z if (r['arm'],r['group'])==(arm,g)]
            v={(int(r['stage']),int(r['round'])):float(r['weighted_loss']) for r in group}
            assert len(v)==45
            curve=[mean(v[t,i] for t in range(2,11)) for i in range(1,6)]
            diff=[v[t,5]-v[t,2] for t in range(2,11)]
            out.append(dict(arm=arm,group=g,**{f'round{i}':a for i,a in enumerate(curve,1)},
                          r5_minus_r2=mean(diff),positive_stages=sum(d>0 for d in diff)))
            print(arm,g,*[round(v,4) for v in curve],round(mean(diff),4),sum(d>0 for d in diff))
    save(root/'TRAIN_ROUND_SUMMARY.csv',out)


def evaluator():
    d=read('ARCHIVE_DIAGNOSTICS.csv')
    for arm in ('equal','shared'):
        f=[r for r in d if r['arm']==arm and int(r['stage'])>1]
        for method in ('identity','translation','mean_only','full'):
            a=[r for r in f if r['branch']==method]
            assert len(a)==9
            print(arm,method,round(mean(float(r['all_pct']) for r in a),4))
        for r in f:
            if r['branch']=='full' and r['raw_response_rms']:
                print(arm,r['stage'],*[round(float(r[k]),5) for k in ('raw_response_rms','residual_rms',
                                                                    'mean_error','relative_scatter_error')])


if __name__=='__main__':
    margins()
    rounds()
    evaluator()
