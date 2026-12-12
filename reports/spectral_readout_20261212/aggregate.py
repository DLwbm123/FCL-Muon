"""Export complete, count-verified pairs. Never fill in absent trajectories."""
import argparse
import csv
from pathlib import Path
from statistics import mean

DEST = Path(__file__).resolve().parent
ORDER = [('ir',0,'adamw'),('ir',1,'adamw'),('ir',0,'equal'),('ir',1,'equal'),
         ('ir',2,'equal'),('cifar',1,'equal'),('ir',2,'adamw'),('cifar',1,'adamw')]
RATE = {'all':'samples','old':'old_n','new':'new_n','old_within':'old_n',
        'new_within':'new_n','old_to_new':'old_n','new_to_old':'new_n'}


def save(path, rows):
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def split_errors(rows):
    """Each hit in the full classifier must be a hit within its label group."""
    result=[]
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        if a['stage']=='1':
            continue
        for group in ('old','new'):
            n=int(a[group+'_n'])
            assert a[group+'_n']==b[group+'_n'] and n>0
            hit,within = group+'_hits',group+'_within_hits'
            diff=int(b[hit])-int(a[hit])
            internal=int(b[within])-int(a[within])
            blocked=[int(r[within])-int(r[hit]) for r in (a,b)]
            assert min(blocked)>=0 and diff==internal-(blocked[1]-blocked[0])
            result.append(dict(dataset=a['dataset'],seed=a['seed'],arm=a['arm'],stage=a['stage'],
                group=group,n=n,net_hits=diff,within_net_hits=internal,
                lda_blocked_hits=blocked[0],angle_blocked_hits=blocked[1],
                additional_blocked_hits=blocked[1]-blocked[0],net_pp=100*diff/n,
                within_net_pp=100*internal/n,additional_blocked_pp=100*(blocked[1]-blocked[0])/n))
    return result


def summarize(src, out):
    out.mkdir(exist_ok=True)
    raw, totals, comparisons = [], {}, []
    for i, key in enumerate(ORDER):
        file = src/f'table_{i}.csv'
        if not file.exists():
            continue
        rows = list(csv.DictReader(file.open()))
        assert len(rows)==20 and all((r['dataset'],int(r['seed']),r['arm'])==key for r in rows)
        for t in range(1,11):
            a,b = rows[2*t-2:2*t]
            assert int(a['stage'])==int(b['stage'])==t and a['head']=='lda' and b['head']=='angle'
            assert all(a[k]==b[k] for k in ('samples','old_n','new_n'))
            for k in ('old','new'):
                assert int(b[k+'_hits'])-int(a[k+'_hits'])==int(b[k+'_gain'])-int(b[k+'_loss'])
            for r in (a,b):
                assert int(r['hits'])==int(r['old_hits'])+int(r['new_hits'])
                assert int(r['samples'])==int(r['old_n'])+int(r['new_n'])
                for metric,den in RATE.items():
                    num = 'hits' if metric=='all' else metric if '_to_' in metric else metric+'_hits'
                    r[metric+'_pct'] = 100*int(r[num])/int(r[den]) if int(r[den]) else None
                raw.append(r)
        for j,head in enumerate(('lda','angle')):
            h = rows[j::2]
            metrics = {k:mean(r[k+'_pct'] for r in h[1:]) for k in RATE}
            metrics.update(ten=mean(r['all_pct'] for r in h),early=mean(r['all_pct'] for r in h[1:4]),
                           late=mean(r['all_pct'] for r in h[4:]),t10=h[-1]['all_pct'],
                           t10old=h[-1]['old_pct'],t10new=h[-1]['new_pct'])
            totals[(*key,head)] = metrics
    assert raw
    save(out/'PER_STAGE.csv',raw)
    save(out/'DECOMPOSITION.csv',split_errors(raw))
    def row(key,values):
        return dict(dataset=key[0],seed=key[1],arm=key[2],head=key[3],**values)
    save(out/'SUMMARY.csv',[row(k,v) for k,v in totals.items()])
    for k,v in totals.items():
        if k[-1]=='angle':
            a = totals[(*k[:-1],'lda')]
            comparisons.append(row(k,{m+'_pp':v[m]-a[m] for m in v}))
    save(out/'ANGLE_MINUS_LDA.csv', comparisons)
    cross = []
    for k,v in totals.items():
        if k[2]=='equal' and (*k[:2],'adamw',k[3]) in totals:
            a = totals[(*k[:2],'adamw',k[3])]
            cross.append(row(k,{m+'_pp':v[m]-a[m] for m in v}))
    if cross:
        save(out/'EQUAL_MINUS_ADAMW.csv',cross)
    for r in comparisons:
        print(r['dataset'],r['seed'],r['arm'],*(round(r[k+'_pp'],4) for k in ('all','old','new','ten','t10','t10old','t10new','late')))
    ir = [c for c in comparisons if c['dataset']=='ir' and c['arm']=='equal']
    cf = [c for c in comparisons if c['dataset']=='cifar' and c['arm']=='equal']
    if len(ir)!=3 or not cf:
        print('Joint gate pending')
        return
    avg = {m:mean(c[m] for c in ir) for m in ('all_pp','old_pp','new_pp')}
    gate = (min(c['all_pp'] for c in ir)>0 and avg['all_pp']>=.15 and
            avg['old_pp']>=-.05 and avg['new_pp']>=.25 and cf[0]['all_pp']>=-.10)
    print('IR',avg,'CIFAR',cf[0]['all_pp'],'Joint gate',gate)
    save(out/'GATE.csv',[dict(**avg,min_ir=min(c['all_pp'] for c in ir),cifar_pp=cf[0]['all_pp'],passed=gate)])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=DEST)
    args=p.parse_args()
    summarize(args.root,args.out)
