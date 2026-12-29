"""One-stage retention, with shared training and evaluation-only old samples."""
import copy
import gc
import json
import os
from pathlib import Path
import random
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import linear

import engine
import geometry
import matrix
import worker
import previous as base
from engine import log, observe, packed, features
from limits import ROOT, guard, save
from research.stat_ablation.runtime import setup
from research.stat_ablation.oat import lda
from research.route_compare_20261102 import pilot as route

SOURCE=Path(os.environ['PREV_RUN'])
SCALES={'Zero':0.,'Half':.5,'FF':1.,'G125':1.25,'G150':1.5,'G200':2.}
MATCH=('FF','G125','G150','G200','Norm')


def prepare(p,seed,t):
    P,Q,V=base.groups(p,seed,t)
    p.keep,p.tokens,p.packets=True,[],{}
    n=202612290+100*seed+t
    torch.manual_seed(n)
    random.seed(n)
    np.random.seed(n)
    with patch.object(route,'split_support_query',return_value=(P,[[] for _ in P])):
        p.initialize_task()
    assert p.s['stats_records'][-1]['samples']==sum(map(len,P))
    assert p.tokens==[len(g)*p.model.backbone.patch_embed.num_patches for g in P]
    assert all(not b.count_nonzero() for b in p.model.b_parameters())
    inputs=base.grams(p,t)
    with observe(p.model):
        pre=[features(p,0,g) for g in P]
    return P,Q,V,inputs,pre


@torch.no_grad()
def install(p,B):
    for b,v in zip(p.model.b_parameters(),torch.from_numpy(B),strict=True):
        b.copy_(v)


@torch.no_grad()
def fit(p,t,P,pre,state,mu,B):
    install(p,B)
    with observe(p.model):
        post=[features(p,0,g) for g in P]
    packages=packed(p,pre,post,t)
    updated,centers,_=worker.actual(packages,pre,post,state,mu,20)
    count=int(updated['counts'].sum())
    assert count==int(state['counts'].sum())+sum(map(len,P))
    _,w,bias=lda(centers,updated['scatter'],count)
    assert len(w)==20*t
    return (w.cuda().float(),bias.cuda().float()),updated,centers


@torch.no_grad()
def predict(p,head,split,ids):
    guard()
    with observe(p.model):
        z,y=features(p,split,ids)
        assert y.tolist()==[p.manifest['labels'][('train','test')[split]][i] for i in ids]
        logits=linear(z.cuda().float(),*head)
        assert torch.isfinite(logits).all()
    return logits.cpu().numpy(),y.numpy()


def duplicate(p):
    branch=copy.copy(p)
    branch.model=copy.deepcopy(p.model)
    branch.s=copy.deepcopy(p.s)
    return branch


def restore(anchor,seed,t,state,mu):
    parent=duplicate(anchor)
    P,Q,V,inputs,pre=prepare(parent,seed,t)
    ref=json.loads((SOURCE/f'point_{seed}_{t}.json').read_text())
    assert (ref['seed'],ref['stage'])==(seed,t) and ref['reference_verified']
    assert ref['sizes']=={k:list(map(len,g)) for k,g in zip('PQV',(P,Q,V))}
    assert ref['solver']['visits']==25*sum(map(len,P))
    assert ref['solver']['perm']==base.permutations(seed,t)
    with np.load(SOURCE/f'cache_{seed}_{t}.npz',allow_pickle=False) as z:
        assert np.array_equal(z['A'],inputs[2])
        f=z['f'].astype(np.float32)
        w=(z['f']+z['residuals'].sum(0)).astype(np.float32)
    # Keep a pre-merge parent for the shared baseline and the prior FW audit.
    hw,_,_=fit(parent,t,P,pre,state,mu,w)
    hf,prior,centers=fit(parent,t,P,pre,state,mu,f)
    p=duplicate(parent)
    for a in p.model.adapters.values():
        a.merge()
    p.s['history'].commit(t-1,p.s.pop('pending'))
    assert p.s['history'].committed==set(range(t))
    p.s.update(task=t,round=0,phase='task_start',stat_branches={'full':prior},
               unified_stats=prior,oat_means=centers)
    log('restored branch',seed,t,'prior P',sum(map(len,P)),'sealed',sum(map(len,V)))
    return p,prior,centers,parent,V,f,w,hf,hw,ref


def classify(vals,y):
    return vals.argmax(1)==y


def count(mask):
    return int(np.count_nonzero(mask))


def outcome(vals,y,cut,initial=None):
    correct=classify(vals,y)
    assert np.all(y<cut) if initial is not None else np.all(y>=cut)
    old=initial is not None
    within=(vals[:,:cut].argmax(1)==y if old else vals[:,cut:].argmax(1)+cut==y)
    crossing=(vals.argmax(1)>=cut) if old else (vals.argmax(1)<cut)
    assert not np.any(correct & ~within)
    result=dict(n=len(y),hits=count(correct),within=count(within),cross=count(crossing),
                stolen=count(within & ~correct))
    if old:
        result.update(start=count(initial),kept=count(initial & correct),
                      lost=count(initial & ~correct),recovered=count(~initial & correct),
                      lost_cross=count(initial & ~correct & crossing),
                      lost_internal=count(initial & ~within))
    return result


def comparison(y,results,initial,cal):
    a=classify(results['FW'],y)
    out={}
    for k in ('FF',cal,'Norm'):
        b=classify(results[k],y)
        win,lose=a & ~b,b & ~a
        out[k]=dict(won=count(win),lost=count(lose))
        if initial is not None:
            out[k].update(kept_won=count(win & initial),kept_lost=count(lose & initial))
    return out


def branch(anchor,seed,t,state,mu):
    name=f'point_{seed}_{t}.json'
    if (ROOT/name).exists():
        prior=json.loads((ROOT/name).read_text())
        assert prior['verified'] and (prior['seed'],prior['from_task'])==(seed,t)
        log('reuse',seed,t)
        return
    guard()
    start=time.monotonic()
    u=t+1
    cut=20*t
    before=anchor.accesses['test_loaded']
    p,prev,centers,parent,oldV,f0,w0,hf,hw,ref=restore(anchor,seed,t,state,mu)
    P,Q,V,inputs,pre=prepare(p,seed,u)
    log('start',seed,t,u,'sizes',*[sum(map(len,a)) for a in (P,Q,V)])
    arrays,rec=base.train(p,P,seed,u,inputs,f'cache_{seed}_{u}',base.permutations(seed,u))
    arms,geo=geometry.construct(arrays['f'],arrays['residuals'],arrays['shuffled'],arrays['A'])
    scales=dict(SCALES,Norm=geo['s'])
    arms={a:(v*arrays['f']).astype(np.float32) for a,v in scales.items()} | {'FW':arms['FW'].astype(np.float32)}
    heads,query={},{}
    for arm,B in arms.items():
        heads[arm]=fit(p,u,P,pre,prev,centers,B)[0]
        q,y=predict(p,heads[arm],0,sum(Q,[]))
        assert np.all(y>=cut)
        query[arm]=count(classify(q,y))
    chosen=min(MATCH,key=lambda a:(abs(query[a]-query['FW']),scales[a]))
    lock=dict(chosen=chosen,beta=scales[chosen],scales=scales,hits=query,n=len(y))
    path=f'lock_{seed}_{t}.json'
    if (ROOT/path).exists():
        assert lock==json.loads((ROOT/path).read_text())
    else:
        save(path,lock)
    assert anchor.accesses['test_loaded']==before
    log('locked',seed,u,chosen,'Q gap',query[chosen]-query['FW'])
    # Access to held-out images begins here. No state below is used for training.
    old_ids=sum(oldV,[])
    install(parent,f0)
    old_scores,yo=predict(parent,hf,0,old_ids)
    install(parent,w0)
    old_teacher,yo2=predict(parent,hw,0,old_ids)
    assert np.array_equal(yo2,yo)
    assert base.flows(old_scores,old_teacher,yo,cut-20,list(map(len,oldV)))==ref['flows']['V']['FW']
    init=classify(old_scores,yo)
    acquired=classify(old_teacher,yo) & ~init
    install(parent,f0)
    test_old_ids=[i for j in range(t) for i in p.ids('test',j)]
    test_new_ids=p.ids('test',t)
    ts,yt=predict(parent,hf,1,test_old_ids)
    initial_test=classify(ts,yt)
    assert np.all(yt<cut)
    dev,old,tests={},{},{}
    ids=sum(V,[])
    for a,B in arms.items():
        install(p,B)
        dev[a],yn=predict(p,heads[a],0,ids)
        old[a],yv=predict(p,heads[a],0,old_ids)
        assert np.array_equal(yv,yo)
        tests[a],ya=predict(p,heads[a],1,test_old_ids+test_new_ids)
        assert np.array_equal(ya[:len(yt)],yt)
        log('assessed',seed,u,a)
    accessed=anchor.accesses['test_loaded']-before
    assert accessed==len(yt)+len(arms)*len(ya)
    masks={'old_test':ya<cut,'earlier_test':ya<cut-20,
           'recent_test':(ya>=cut-20)&(ya<cut),'new_test':ya>=cut}
    results,pairs={},{}
    def register(group,scores,labels,initial=None):
        results[group]={a:outcome(v,labels,cut,initial) for a,v in scores.items()}
        pairs[group]=comparison(labels,scores,initial,chosen)
    register('new_dev',dev,yn)
    register('recent_dev',old,yo,init)
    for key,m in masks.items():
        past=None if key=='new_test' else initial_test[m[:len(yt)]]
        register(key,{a:v[m] for a,v in tests.items()},ya[m],past)
    seen={a:dict(n=len(ya),hits=count(classify(v,ya))) for a,v in tests.items()}
    follow=dict(n=count(acquired),**{a:count(acquired & classify(v,yo)) for a,v in old.items()})
    save(name,dict(seed=seed,from_task=t,task=u,lock=lock,eval=results,pairs=pairs,all_seen=seen,
                   sizes={k:list(map(len,g)) for k,g in zip('PQV',(P,Q,V))},
                   follow=follow,visits=rec['visits'],cumulative_error=max(rec['errors'].values()),
                   geometry_error=max(geo['fp32_errors'].values()),verified=True,test_loaded=accessed,
                   seconds=round(time.monotonic()-start,2),peak=torch.cuda.max_memory_allocated()))
    log('point',seed,t,u,chosen,'V gap hits',results['new_dev']['FW']['hits']-results['new_dev'][chosen]['hits'],
        'recent kept gap',results['recent_dev']['FW']['kept']-results['recent_dev'][chosen]['kept'],guard())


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
        log('restored',seed,t,ref,guard())
    check=engine.verify_end(p,state,mu,seed)
    save(end,dict(bases=bases,**check))
    worker.PIXELS.clear()
    log('verified',seed,check,guard())


if __name__=='__main__':
    assert torch.cuda.device_count()==1
    setup()
    engine.Runner=base.Runner
    matrix.check()
    log('ready',torch.cuda.get_device_name(),guard())
    for i in (0,1,2):
        run(i)
        gc.collect()
    save('complete.json',dict(points=9,used=guard(),peak=torch.cuda.max_memory_allocated()))
    log('complete')
