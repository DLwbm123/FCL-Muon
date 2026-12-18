"""Replay on frozen native paths. Each intervention changes only the current B factors."""
import json
import os
import time
import math
import torch
from torch.nn.functional import linear

import worker as prior
import run as history
from limits import ROOT, guard
from references import read, save, COUNTS
from blocks import ARMS, source, candidates


def dump(name,rows):
    f=ROOT/(name+'.csv')
    tmp=f.with_suffix('.part')
    save(tmp,rows)
    tmp.replace(f)


def key(r):
    return int(r['seed']),r['arm'],int(r['stage']),r['cell']


def assign(model,values):
    for i,a in model.adapters.items():
        assert not a.merged
        a.Bq.copy_(values[i,'q'])
        a.Bv.copy_(values[i,'v'])


def logits(z,mu,scatter,n):
    _,w,b=prior.lda(mu,scatter,n)
    out=linear(z.float().cuda(),w.float().cuda(),b.float().cuda()).cpu()
    assert torch.isfinite(out).all()
    return out


def evaluate(p,t,pre,previous,meta):
    prev,mu,truth_prev=previous
    cpt=p.cfg['cpt']
    cut=(t-1)*cpt
    post=prior.train_features(p,t)
    packets=prior.packed(p,pre,post,t)
    nxt,updated,maps=prior.actual(packets,pre,post,prev,mu,cpt)
    n=nxt['counts'].sum()
    assert int(n)==sum(len(p.ids('train',j))for j in range(t))
    current=sum(float((x.double()-z.double()).square().sum())
                for (x,_),(z,_) in zip(pre,post,strict=True))/sum(len(x)for x,_ in pre)
    # Privileged re-evaluation only after both deployable states have been computed.
    groups=[prior.train_features(p,j)for j in range(1,t)]+[post]
    _,truth,_=prior.oracle(p,groups)
    branches,d=history.states(t,prev,mu,truth_prev,nxt,updated,truth,maps,cpt)
    oat,plain=prior.drift_metrics(truth_prev,truth,maps,cpt,{})
    u=oat['raw_ss']/cut
    i=oat['residual_ss']/cut
    assert math.isclose(i,d['mu_innovation'],rel_tol=1e-9,abs_tol=1e-12)
    geom=dict(**meta,U=u,I=i,I_over_U=i/u,full_I=plain['residual_ss']/cut,
              current_mse=current,**d)
    z,y=prior.test_features(p,t)
    rows=history.scores(z,y,branches,n,cut,meta)
    base=logits(z,updated,nxt['scatter'],n).argmax(1)==y
    assert int(base.sum())==rows[0]['hits']
    full=logits(z,nxt['means'],nxt['scatter'],n)
    c=prior.count(full,y,cut,base)
    rows.append(dict(**meta,cell='full',**{k:c[k]for k in COUNTS},**history.margins(full,y,cut)))
    points=[{k:v for k,v in r.items()if not k.startswith('adj_')}for r in rows]
    return points,geom,(nxt,updated,truth)


def check_native(rows,geom,book):
    assert {r['cell'] for r in rows}=={'actual','one_step','joint','full'}
    for r in rows:
        k=key(r)
        prior.compare(r,book[k],COUNTS,k)
    ref=book[key(rows[0])]
    for field in ('U','I'):
        assert math.isclose(geom[field],float(ref[field]),rel_tol=1e-6,abs_tol=1e-10),(
            key(rows[0]),field,geom[field],ref[field])


def terminal(model,path):
    cp=torch.load(path.with_name('latest.pt'),map_location='cpu',weights_only=False,mmap=True)
    assert cp['state']['merges']==list(range(10))
    delta=max(float((a.base.weight.cpu()-cp['model'][f'backbone.blocks.{j}.attn.qkv.base.weight']).abs().max())
              for j,a in model.adapters.items())
    assert delta==0.,delta
    return delta


@torch.no_grad()
def replay(idx,seed,arm,early,book):
    spec=('ir','rrs',seed,arm)
    ctrl=prior.selected(spec)
    p,cpt,prev,_=prior.restore(spec,ctrl)
    state=(prev,prev['means'],prev)
    loaded=tested=matches=0
    blocks=[]
    points=[]
    diag=[]
    n_cases=0
    for t in range(2,3 if early else 11):
        begin=time.time()
        guard()
        native,choices,records=candidates(seed,arm,t)
        pre=prior.train_features(p,t)
        for (x,y),ids in zip(pre,p.manifest['partitions']['train'][t-1],strict=True):
            assert len(ids)==len(x) and torch.equal(y,torch.tensor([p.manifest['labels']['train'][u] for u in ids]))
        loaded+=sum(len(x)for x,_ in pre)
        prior.install_factors(p.model,native,t)
        record=early or t>2
        if record:
            blocks.extend(records)
            dump(f'blocks_{idx}',blocks)
        for mode in choices if record else ['native']:
            guard()
            if mode!='native':
                assign(p.model,choices[mode])
            meta=dict(seed=seed,arm=arm,stage=t,mode=mode)
            rows,d,proposal=evaluate(p,t,pre,state,meta)
            loaded+=int(proposal[0]['counts'].sum())
            tested+=int(rows[0]['samples'])
            if mode=='native':
                check_native(rows,d,book)
                matches+=len(rows)
                carry=proposal
            if record:
                n_cases+=1
                points.extend(rows)
                diag.append(d)
                dump(f'points_{idx}',points)
                dump(f'diag_{idx}',diag)
            print('case',idx,t,mode,rows[0]['hits'],round(time.time()-begin,2),guard(),int(time.time()))
        # Always merge the original FP32 numbers, never any reconstituted endpoint.
        assign(p.model,choices['native'])
        for i,a in p.model.adapters.items():
            assert all(torch.equal(x.cpu(),y) for x,y in zip((a.A,a.Bq,a.Bv),native['layers'][i],strict=True))
            a.merge()
        state=carry
        assert p.accesses==dict(train_loaded=loaded,test_loaded=tested),p.accesses
    delta='' if early else terminal(p.model,source(seed,arm,10))
    assert n_cases==(4 if early else 24)
    dump(f'verified_{idx}',[dict(seed=seed,arm=arm,phase='T2' if early else 'later',
         cases=n_cases,blocks=len(blocks),native_matches=matches,terminal_abs=delta,
         **p.accesses,peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,2))])
    print('verified',idx,n_cases,guard(),int(time.time()))


if __name__=='__main__':
    assert __debug__ and torch.cuda.device_count()==1
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    assert uid.startswith('GPU-') and str(torch.cuda.get_device_properties(0).uuid).lower().replace('gpu-','')==uid[4:].lower()
    prior.setup()
    anchors={key(r):r for r in read(ROOT/'anchors.csv')}
    assert len(anchors)==216
    for seed in range(3):
        for arm in ARMS:
            assert all(source(seed,arm,t).is_file()for t in range(2,11))
            assert source(seed,arm,10).with_name('latest.pt').is_file()
    print('ready',guard(),int(time.time()))
    prior.Indexed.__getitem__=prior.lookup
    for idx in range(12):
        if (ROOT/f'verified_{idx}.csv').exists():
            continue
        print('begin',idx,guard(),int(time.time()))
        torch.cuda.reset_peak_memory_stats()
        replay(idx,(idx%6)//2,ARMS[idx%2],idx<6,anchors)
        torch.cuda.empty_cache()
    print('complete',guard(),int(time.time()))
