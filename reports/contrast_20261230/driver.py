"""One forward pass: immutable acquisition gate and transported old ordering."""
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import linear

import contrast
import engine
import previous as base
import previous_step as stage
import geometry
import worker
from limits import ROOT, guard, save
from engine import log, observe, features, packed
from research.stat_ablation.runtime import setup
from research.stat_ablation.oat import lda

SOURCE=Path(os.environ['SECOND_RUN'])
ARMS=('FF','FW','G150','G200','X1')


@torch.no_grad()
def build(p,t,P,pre,state,centers,B):
    stage.install(p,B)
    with observe(p.model):
        post=[features(p,0,g) for g in P]
    packets=packed(p,pre,post,t)
    updated,mu,_=worker.actual(packets,pre,post,state,centers,20)
    n=int(updated['counts'].sum())
    assert n==int(state['counts'].sum())+sum(map(len,P))
    _,w,bias=lda(mu,updated['scatter'],n)
    assert len(w)==20*t
    return (w.cuda().float(),bias.cuda().float()),mu[:-20].cpu().numpy(),post


@torch.no_grad()
def collect(p,head,old_head,ids):
    with observe(p.model):
        x,y=features(p,0,ids)
        assert y.tolist()==[p.manifest['labels']['train'][i] for i in ids]
        scores=linear(x.cuda().float(),*head)
        assert torch.isfinite(scores).all()
    return scores.cpu().numpy(),contrast.logits(old_head,x),y.numpy()


def record(scores,baseline,ref,y,cut,isold):
    count=stage.count
    a=scores.argmax(1)
    correct=a==y
    matched=baseline.argmax(1)==y
    o=stage.outcome(scores,y,cut,ref.argmax(1)==y if isold else None)
    o.update(won=count(correct & ~matched),ceded=count(matched & ~correct))
    if isold:
        prev=ref.argmax(1)==y
        o.update(won_kept=count(correct & ~matched & prev),
                 lost_kept=count(matched & ~correct & prev),
                 lost_rank=count(prev & ~correct & (a<cut)))
        assert o['lost_rank']+o['lost_cross']==o['lost']
    return o


def evaluate(acquired,bridge,prev,labels,cut,isold):
    # All methods use the very same original model for the prior correctness set.
    original=contrast.centered(prev) if isold else None
    out={}
    def add(tag,vals,base_scores):
        row=record(vals,base_scores,prev,labels,cut,isold)
        if isold:
            z=contrast.centered(vals[:,:cut])
            row['err']=float(np.square(z-original).sum()/max(1.,np.square(original).sum()))
            row['swapped']=stage.count(z.argmax(1)!=prev.argmax(1))
        out[tag]=row
    for teacher,(native,h) in acquired.items():
        add(teacher,native,native)
        for mode,model in bridge[teacher].items():
            if teacher!='FW' and mode!='cell':
                continue
            vals=contrast.combine(native,contrast.transform(h,model))
            add(teacher+'_'+mode,vals,native)
        if teacher=='FW':
            add('FW_prior',contrast.combine(native,prev if isold else native[:,:cut]),native)
            add('FW_parallel',contrast.combine(native,acquired['FF'][0][:,:cut]),native)
    for name,row in out.items():
        origin=out[name.split('_')[0]]
        assert row['cross']==origin['cross']
        if isold:
            assert row['lost_cross']==origin['lost_cross']
        else:
            assert row['hits']==origin['hits'] and row['within']==origin['within']
    if isold:
        assert out['FW_prior']['lost_rank']==out['FW_prior']['recovered']==0
    return out


def branch(anchor,seed,t,state,mu):
    name=f'point_{seed}_{t}.json'
    if (ROOT/name).exists():
        prior=json.loads((ROOT/name).read_text())
        assert prior['verified'] and (prior['seed'],prior['source'])==(seed,t)
        log('reuse',seed,t)
        return
    guard()
    start=time.monotonic()
    u=t+1
    cut=20*t
    p,old,centers,parent,oldV,f0,w0,hf,hw,ref=stage.restore(anchor,seed,t,state,mu)
    _,oldQ,copyV=base.groups(parent,seed,t)
    assert copyV==oldV
    P,Q,V,inputs,pre=stage.prepare(p,seed,u)
    sizes={k:list(map(len,v)) for k,v in zip('PQV',(P,Q,V))}
    cache=json.loads((SOURCE/f'cache_{seed}_{u}.json').read_text())
    assert cache['perm']==base.permutations(seed,u) and cache['sizes']==sizes['P']
    assert max(cache['errors'].values())<=1e-5 and cache['visits']==25*sum(sizes['P'])
    with np.load(SOURCE/f'cache_{seed}_{u}.npz',allow_pickle=False) as arrays:
        assert np.array_equal(arrays['A'],inputs[2])
        all_arms,geo=geometry.construct(arrays['f'],arrays['residuals'],arrays['shuffled'],arrays['A'])
    assert max(geo['fp32_errors'].values())<=1e-5
    arms={k:all_arms[k].astype(np.float32) for k in ARMS}
    del all_arms
    heads,models,diag={},{},{}
    old_head=tuple(z.detach().cpu().double().numpy() for z in hf)
    for k,B in arms.items():
        head,after_mu,post=build(p,u,P,pre,old,centers,B)
        heads[k]=head
        models[k],diag[k]=contrast.fit(pre,post,old_head,centers.cpu().numpy(),after_mu,
                                       202612301+100*seed+t,controls=k=='FW')
    lock=f'lock_{seed}_{t}.json'
    if (ROOT/lock).exists():
        assert diag==json.loads((ROOT/lock).read_text())
    else:
        save(lock,diag)
    log('fit',seed,u,diag['FW']['residual_df'])
    assert anchor.accesses['test_loaded']==0
    stage.install(parent,f0)
    measurements={}
    for key,groups in [('oldV',oldV),('oldQ',oldQ),('newV',V),('newQ',Q)]:
        ids=sum(groups,[])
        isold=key.startswith('old')
        if isold:
            prior,y=stage.predict(parent,hf,0,ids)
        else:
            prior=None
            y=np.array([p.manifest['labels']['train'][i] for i in ids])
        acquired={}
        for k,B in arms.items():
            stage.install(p,B)
            scores,h,y2=collect(p,heads[k],old_head,ids)
            assert np.array_equal(y2,y)
            acquired[k]=(scores,h)
        measurements[key]=evaluate(acquired,models,prior,y,cut,isold)
    past=json.loads((ROOT/f'check_{seed}_{t}.json').read_text())
    assert past['sizes']==sizes
    for group,key in [('new_dev','newV'),('recent_dev','oldV')]:
        for k in ['FF','FW','G150','G200']:
            assert all(measurements[key][k][field]==v for field,v in past[group][k].items()),(key,k)
    assert measurements['oldV']['FF']['start']==ref['flows']['V']['FF']['HH']
    assert anchor.accesses['test_loaded']==0
    save(name,dict(seed=seed,source=t,task=u,groups=measurements,sizes=sizes,fit=diag,
                   verified=True,test_loaded=0,seconds=round(time.monotonic()-start,2),
                   peak=torch.cuda.max_memory_allocated()))
    row=measurements['oldV']
    log('point',seed,t,u,[(k,row[k]['hits'],row[k]['kept']) for k in ['FF','FW','FW_cell','FW_identity','FW_raw']],guard())


def run(seed):
    end=f'end_{seed}.json'
    if (ROOT/end).exists():
        assert all((ROOT/f'point_{seed}_{t}.json').exists() for t in base.STAGES)
        return
    log('loading',seed,guard())
    p,state,mu=engine.load(seed)
    worker.attach(p.raw)
    worker.Indexed.__getitem__=worker.lookup
    bases=[]
    for t in range(2,11):
        worker.PIXELS.clear()
        guard()
        p.s.update(task=t-1,round=0,phase='task_start',stat_branches={'full':state},unified_stats=state)
        if t in base.STAGES:
            branch(p,seed,t,state,mu)
            gc.collect()
        p.keep,p.tokens,p.packets=False,[],{}
        engine.reset(seed,t)
        p.initialize_task()
        payload=torch.load(engine.factor(seed,t),map_location='cpu',weights_only=True)
        assert payload['task']==t and len(payload['layers'])==12
        ref=engine.check_ref(p,payload)
        bases.append(dict(stage=t,**ref))
        state,mu=engine.advance_archive(p,t,payload,state,mu)
        log('restored',seed,t,guard())
    check=engine.verify_end(p,state,mu,seed)
    assert p.accesses['test_loaded']==0
    save(end,dict(bases=bases,**check))
    worker.PIXELS.clear()
    log('verified',seed,check,guard())


if __name__=='__main__':
    assert torch.cuda.device_count()==1
    setup()
    engine.Runner=base.Runner
    log('ready',torch.cuda.get_device_name(),guard())
    for i in (0,1,2):
        run(i)
        gc.collect()
    save('complete.json',dict(points=9,used=guard(),peak=torch.cuda.max_memory_allocated()))
    log('complete')
