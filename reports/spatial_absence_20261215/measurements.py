"""Freeze all training-only risks before any evaluation on historical tests."""
import csv
import math
import os
from pathlib import Path
import time
import torch
from torch.nn.functional import linear
from stage import ROOT, guard, log, prior, save, FOLDS, ARMS, POINTS
from research.stat_ablation.oat import lda
from research.stat_ablation.statistics import local_packet,projection
from reports.transport_width_20261206.replay import choose_weights, fit, nested_basis


def write(path, rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp,path)


def centers(z,y):
    n=torch.bincount(y,minlength=20)
    return torch.zeros((20,768),dtype=torch.double).index_add_(0,y,z.double())/n.clamp_min(1)[:,None],n


def predict(pre,post,slots,group,old,basis):
    pairs=[(pre[slots==k].double(),(post[slots==k].double()-pre[slots==k].double())) for k in group]
    weights,band,eff=choose_weights(pairs,old)
    a,b=fit(pairs,basis,None if math.isinf(band) else weights)[0][64]
    return a,b,band,eff


def risk(logits,y,inside):
    assert len(y) and inside[y].all() and torch.isfinite(logits).all()
    own=logits.gather(1,y[:,None]).flatten()
    wrong=logits.clone().scatter_(1,y[:,None],-math.inf)
    gap=wrong.max(1).values-own
    within=int((logits.masked_fill(~inside,-math.inf).argmax(1)==y).sum())
    hits=int((logits.argmax(1)==y).sum())
    assert within>=hits
    return dict(n=len(y),risk=float(gap.double().mean()),hits=hits,within=within,stolen=within-hits)


def scores(z,mu,precision):
    w=mu@precision
    return linear(z.double(),w,-.5*(w*mu).sum(1))


def prefix(prefix,metrics):
    return {prefix+'_'+k:v for k,v in metrics.items()}


@torch.no_grad()
def measure(data,key):
    sizes=data['sizes']
    seed,t=data['seed'],data['t']
    base=dict(seed=seed,stage=t)
    cut=(t-1)*20
    old=data['history']
    prior_mu=data['means']
    n=sum(sizes)
    slots=torch.arange(10).repeat_interleave(torch.tensor(sizes))
    vslots=torch.arange(10).repeat_interleave(torch.tensor(data['validation']))
    pre=data['pre'][:n]
    labels=data['y']-cut
    y,v=labels[:n],labels[n:]
    m0,totals=centers(pre,y)
    assert totals.min()>0 and len(totals)==20 and len(prior_mu)==cut
    precision=lda(prior_mu,old['scatter'],old['counts'].sum())[0]
    basis=nested_basis()
    assert torch.equal(basis[:,:64],projection(768,64))
    rows=[]
    for f,group in enumerate(FOLDS):
        mask=torch.isin(slots,torch.tensor(group))
        active=torch.bincount(y[mask],minlength=20)>0
        missing=~active
        query=missing[v]
        assert query.any() and active.any() and not torch.isin(vslots[query],torch.tensor(group)).any()
        for source,donors in enumerate(FOLDS):
            from_mask=torch.isin(slots,torch.tensor(donors))
            direct=torch.bincount(y[from_mask],minlength=20)>0
            if f==source:
                assert not direct[v[query]].any()
            for arm in ARMS:
                val=data['post'][source,arm]
                post,z=val[:n],val[n:][query]
                a,b,band,eff=predict(pre,post,slots,group,old,basis)
                mu,_=centers(post[mask],y[mask])
                mu[missing]=m0[missing]@a.T+b
                pred=risk(scores(z,mu,precision),v[query],missing)
                # Only the audit branch gets post-update support from outside G.
                exact=mu.clone()
                exact[missing]=centers(post,y)[0][missing]
                ref=risk(scores(z,exact,precision),v[query],missing)
                rows.append(dict(**base,fold=f,source=source,arm=arm,
                    active=int(active.sum()),missing=int(missing.sum()),fit=int(mask.sum()),
                    represented=int(torch.unique(v[query]).numel()),source_seen=int(direct[v[query]].sum()),
                    bandwidth=band,ess=eff,**pred,**prefix('refit',ref)))
    export=[]
    heads={}
    for arm in ARMS:
        guard()
        val=data['post'][3,arm]
        post=val[:n]
        a,b,band,eff=predict(pre,post,slots,range(10),old,basis)
        exact,_=centers(post,y)
        residual=float((exact-m0@a.T-b).square().sum(1).mean().sqrt())
        drift=float((post.double()-pre.double()).square().sum(1).mean().sqrt())
        packs=[local_packet(pre[slots==k],post[slots==k],y[slots==k],20,basis[:,:64],64)[0] for k in range(10)]
        grouped=[(pre[slots==k],y[slots==k]+cut) for k in range(10)]
        shifted=[(post[slots==k],y[slots==k]+cut) for k in range(10)]
        state,mu=prior.advance(packs,grouped,shifted,old,prior_mu,20)
        assert int(state['counts'].sum())==int(old['counts'].sum())+n
        assert (mu[-20:]-exact).abs().max()<1.e-6
        assert torch.allclose(mu[:cut],prior_mu@a.T+b,rtol=0.,atol=1.e-8)
        _,w,beta=lda(mu,state['scatter'],state['counts'].sum())
        heads[arm]=(w,beta)
        valid=risk(linear(val[n:].double(),w,beta),v+cut,torch.arange(cut+20)>=cut)
        def average(metric,aligned):
            pair=lambda r: (r['fold']==r['source'])==aligned
            current=[r[metric] for r in rows if r['arm']==arm and pair(r)]
            control=[r[metric] for r in rows if r['arm']=='F' and pair(r)]
            assert len(current)==len(control)==(3 if aligned else 6)
            return sum(x-y for x,y in zip(current,control,strict=True))/len(current)
        error=max(data['controls'][g,arm]['block_error'] for g in range(4))
        export.append(dict(**base,arm=arm,proxy=average('risk',True),wrong=average('risk',False),
                 refit=average('refit_risk',True),drift=drift,residual=residual,bandwidth=band,
                 ess=eff,max_norm_error=error,**data['controls'][3,arm],**prefix('v',valid)))
    choice=min(export,key=lambda r:r['proxy'])['arm']
    for r in export:
        r['selected']=int(r['arm']==choice)
        assert all(math.isfinite(r[f]) for f in ('proxy','wrong','history','drift','residual','refit'))
    write(ROOT/f'folds_{key}.csv',rows)
    write(ROOT/f'check_{key}.csv',[dict(**base,**data['checks'])])
    save(dict(heads=heads,banks=data['banks'],seed=seed,t=t,feature=data['post'][3,'F'][:64].clone()),ROOT/f'heads_{key}.pt')
    write(ROOT/f'lock_{key}.csv',export)
    log('locked',key,choice,guard())


if __name__=='__main__':
    prior.setup()
    for s,t in POINTS:
        key=f'{s}_{t}'
        p=ROOT/f'data_{key}.pt'
        if (ROOT/f'lock_{key}.csv').exists():
            continue
        while not p.is_file():
            guard()
            if not Path('/proc/'+(ROOT/'1.pid').read_text().strip()).exists():
                raise RuntimeError('No running producer for '+key)
            time.sleep(10)
        log('read train',key,guard())
        measure(torch.load(p,map_location='cpu',weights_only=True),key)
    log('locks complete',guard())
