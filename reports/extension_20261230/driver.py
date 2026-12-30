"""Current query moments only. All labels from V are evaluation-only."""
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import engine
import previous as base
import previous_step as stage
import geometry
import worker
from limits import ROOT, guard, save
from engine import log, observe, features, packed
from research.stat_ablation.runtime import setup
from research.stat_ablation.oat import lda
from transfer import Space

SOURCE=Path(os.environ['SECOND_RUN'])
TEACHERS={'FW':'', 'G150':'150', 'G200':'200', 'X1':'X'}
ARMS=('FF',*TEACHERS)


@torch.no_grad()
def build_head(p,t,P,pre,state,centers,B):
    stage.install(p,B)
    with observe(p.model):
        post=[features(p,0,g) for g in P]
    packets=packed(p,pre,post,t)
    updated,mu,(_, (T,_))=worker.actual(packets,pre,post,state,centers,20)
    count=int(updated['counts'].sum())
    n=int(state['counts'].sum())
    assert count==n+sum(map(len,P))
    _,w,bias=lda(mu,updated['scatter'],count)
    assert len(w)==20*t
    within=T @ state['scatter'].to(T) @ T.T / n
    return (w.cuda().float(),bias.cuda().float()),mu[:-20],within


def compile_all(basis,query,sizes):
    models,diagnostics={},{}
    for k in TEACHERS:
        full,free,offset,diag=basis.fit(query['FF'],query[k],sizes)
        models[k]=full,free,offset
        diagnostics[k]=diag
    return models,diagnostics


def extend(basis,models,raw):
    x=raw['FF']
    out=dict(raw)
    for teacher,tag in TEACHERS.items():
        full,free,offset=models[teacher]
        out['D'+tag]=basis.dual(x,raw[teacher])
        out['S'+tag]=basis.deploy(x,full)
        if teacher=='FW':
            out['NoOld']=basis.deploy(x,free)
            out['Common']=basis.add(x,(basis.features(x) @ full)[:,20:])
            out['Offset']=basis.add(x,offset)
    return out


def metrics(scores,y,cut,init=None):
    hit=lambda a: scores[a].argmax(1)==y
    n=lambda v:int(v.sum())
    out={}
    for k,x in scores.items():
        v=stage.outcome(x,y,cut,init)
        for other in ('FF','FW'):
            up=hit(k)&~hit(other)
            down=hit(other)&~hit(k)
            v[other+'_won']=n(up)
            v[other+'_lost']=n(down)
            if init is not None:
                v[other+'_kept_won']=n(init&up)
                v[other+'_kept_lost']=n(init&down)
        if k not in ARMS:
            assert np.array_equal(x[:,:cut],scores['FF'][:,:cut])
        out[k]=v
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
    prev=stage.restore(anchor,seed,t,state,mu)
    p,old,centers,parent,oldV,f0,w0,hf,hw,ref=prev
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
    heads,query={},{}
    for k,B in arms.items():
        head,means,within=build_head(p,u,P,pre,old,centers,B)
        heads[k]=head
        query[k],_=stage.predict(p,head,0,sum(Q,[]))
        if k=='FF':
            basis=Space(*(z.detach().cpu().numpy() for z in head),means.cpu().numpy(),within.cpu().numpy())
    models,diagnostics=compile_all(basis,query,sizes['Q'])
    lock=f'lock_{seed}_{t}.json'
    if (ROOT/lock).exists():
        assert diagnostics==json.loads((ROOT/lock).read_text())
    else:
        save(lock,diagnostics)
    log('fitted',seed,u,diagnostics['FW']['n'])
    assert anchor.accesses['test_loaded']==0
    stage.install(parent,f0)
    old_ids=sum(oldV,[])
    prior,yo=stage.predict(parent,hf,0,old_ids)
    init=stage.classify(prior,yo)
    assert int(init.sum())==ref['flows']['V']['FF']['HH']
    newv,oldv={},{}
    for k,B in arms.items():
        stage.install(p,B)
        newv[k],yn=stage.predict(p,heads[k],0,sum(V,[]))
        oldv[k],yk=stage.predict(p,heads[k],0,old_ids)
        assert np.array_equal(yk,yo)
    current=extend(basis,models,newv)
    recent=extend(basis,models,oldv)
    m=metrics(current,yn,cut)
    o=metrics(recent,yo,cut,init)
    assert m['D']['hits']==m['FW']['hits']
    # Compare only the two development groups, never consult the official metrics.
    past=json.loads((ROOT/f'check_{seed}_{t}.json').read_text())
    assert past['sizes']==sizes
    for group,measured in [('new_dev',m),('recent_dev',o)]:
        for k in ['FF','FW','G150','G200']:
            expected=past[group][k]
            assert all(measured[k][key]==v for key,v in expected.items()),(group,k,measured[k],expected)
    assert anchor.accesses['test_loaded']==0
    delta=basis.delta(newv['FF'],newv['FW'])[:,:20]
    estimate=current['S'][:,cut:]-newv['FF'][:,cut:]
    save(name,dict(seed=seed,source=t,task=u,new=m,old=o,sizes=sizes,fit=diagnostics,
                   dev_transfer=dict(mse=float(np.square(delta-estimate).mean()),
                                     zero=float(np.square(delta).mean())),
                   verified=True,test_loaded=0,seconds=round(time.monotonic()-start,2),
                   peak=torch.cuda.max_memory_allocated()))
    log('point',seed,t,u,[(k,m[k]['hits'],o[k]['hits']) for k in ['FF','FW','D','S']],guard())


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
