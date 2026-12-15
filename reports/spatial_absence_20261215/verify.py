"""Replay full-client candidates, only after training-side choices are immutable."""
import csv
import time
from pathlib import Path

import torch
from torch.nn.functional import linear

from fcl.adapter_factors import install_factors
from heads import count
from measurements import write
from stage import (ROOT, guard, log, prior, factor_path, load, prepare, embed, install,
                   split_support_query, POINTS, ARMS)


def locked():
    for s,t in POINTS:
        path=ROOT/f'lock_{s}_{t}.csv'
        if not path.is_file():
            return False
        with path.open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==5 and tuple(r['arm'] for r in rows)==ARMS
        winner=min(rows,key=lambda r:float(r['proxy']))
        assert sum(int(r['selected']) for r in rows)==1 and int(winner['selected'])
        assert all(float(r['max_norm_error'])<=1e-5 for r in rows)
    return True


def mean_margin(scores,y):
    correct=scores.gather(1,y[:,None]).flatten()
    rival=scores.clone().scatter_(1,y[:,None],-torch.inf).max(1).values
    return float((correct-rival).double().mean())


@torch.no_grad()
def verify(seed,t):
    key=f'{seed}_{t}'
    dest=ROOT/f'test_{key}.csv'
    if dest.exists():
        return
    guard()
    h=torch.load(ROOT/f'heads_{key}.pt',weights_only=True,map_location='cpu')
    assert (h['seed'],h['t'])==(seed,t)
    p,_,_=load(seed)
    for j in range(2,t):
        archive=torch.load(factor_path(2+seed,j),map_location='cpu',weights_only=True)
        install_factors(p.model,archive,j)
        for layer in p.model.adapters.values():
            layer.merge()
    basis=torch.load(factor_path(2+seed,t),map_location='cpu',weights_only=True)
    for k,a in p.model.adapters.items():
        a.start(basis['layers'][k][0])
    install(p,h['banks']['F'])
    support,_=split_support_query(p.manifest,t-1,10,20,76103)
    prefix=[i for row in support for i in row][:64]
    z=embed(p,prepare(p,0,[prefix])[0])
    err=float((z-h['feature']).abs().max())
    assert err<=1.e-5 and p.accesses['test_loaded']==0,err
    log('verified',key,err,guard())
    x,y=prepare(p,1,[p.ids('test',j) for j in range(t)])
    assert len(x)==p.accesses['test_loaded'] and len(y.unique())==t*20
    cut=(t-1)*20
    old=y<cut
    rows=[]
    for arm in ARMS:
        guard()
        install(p,h['banks'][arm])
        w,b=h['heads'][arm]
        scores=linear(embed(p,x).cuda(),w.float().cuda(),b.float().cuda()).cpu()
        assert scores.shape==(len(y),cut+20) and torch.isfinite(scores).all()
        if arm=='F':
            base=scores.argmax(1)==y
        metrics=count(scores,y,cut,base)
        for side in ('old','new'):
            assert metrics[side+'_gain']-metrics[side+'_loss']==metrics[side+'_hits']-int(base[old if side=='old' else ~old].sum())
        rows.append(dict(seed=seed,stage=t,arm=arm,**metrics,
                         old_margin=mean_margin(scores[old],y[old]),
                         new_margin=mean_margin(scores[~old],y[~old]),replay_error=err))
    write(dest,rows)
    log('scored',key,guard())


if __name__=='__main__':
    while not locked():
        guard()
        if not Path('/proc/'+(ROOT/'2.pid').read_text().strip()).exists():
            raise RuntimeError('Training-side scoring has not produced all locks')
        time.sleep(10)
    prior.setup()
    assert __debug__ and torch.cuda.device_count()==1
    for seed,t in POINTS:
        verify(seed,t)
        torch.cuda.empty_cache()
    from summarize import summarize
    summarize(ROOT,raw=True)
    log('complete',guard())
