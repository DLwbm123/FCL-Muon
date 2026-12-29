"""Disjoint current-task interventions at a common final round."""
import copy
import gc
import json
import random
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import linear

import engine
import gate
import matrix
import worker
from engine import Pilot, log, observe, packed, features
from limits import ROOT, guard, save
from research.aggregation_utility.pilot import split_indices
from research.stat_ablation.runtime import setup
from research.stat_ablation.oat import lda
from research.route_compare_20261102 import pilot as route

STAGES = (3,6,8)
ARMS = ('F','W','X1','X2','X3','X4')


class Runner(engine.Runner):
    # Use the archived equal-spectrum client for all rounds. The parent engine's
    # alternative optimizer and its single-round step are never invoked.
    adapter_optimizer = Pilot.adapter_optimizer
    step = Pilot.step

    def local_gram(self,k):
        if self.s['round']==4:
            assert k==len(self.endpoints)
            self.endpoints.append(torch.stack([a.detach().cpu() for a in self.model.b_parameters()]))
        return super().local_gram(k)


def groups(p,seed,t):
    support,V=route.split_support_query(p.manifest,t-1,10,20,76103)
    labels=p.manifest['labels']['train']
    P,Q=zip(*(split_indices(g,labels,t-1,k,20,20261213+100000*seed,.25)
              for k,g in enumerate(support)))
    merged=[]
    for k,subsets in enumerate(zip(P,Q,V,strict=True)):
        vec=sum(subsets,[])
        assert sorted(vec)==sorted(p.ids('train',t-1,k)) and subsets[0]
        merged.extend(vec)
    assert len(set(merged))==len(merged) and sorted(merged)==sorted(p.ids('train',t-1))
    assert {labels[i] for ids in P for i in ids}==set(range(20*(t-1),20*t))
    assert sum(map(len,Q)) and sum(map(len,V))
    return list(P),list(Q),V


def grams(p,t):
    history=p.s['history']
    npatch=p.model.backbone.patch_embed.num_patches
    past=[r for r in p.s['stats_records'] if r['kind']=='RRS' and 1<=r['task']<t-1]
    assert len(past)==t-2
    histn=(len(p.ids('train',0))+sum(r['samples'] for r in past))*npatch
    C,H,As=[],[],[]
    for key,layer in p.model.adapters.items():
        A=layer.A.detach().cpu().double().numpy()
        raw=torch.stack(p.packets.pop(key))
        assert torch.allclose(raw.sum(0),p.s['pending'][key],atol=1e-9,rtol=1e-10)
        c=(A@raw.numpy()@A.T)/np.array(p.tokens)[:,None,None]
        h=(A@history.raw[key].cpu().double().numpy()@A.T)/histn
        C.append(.5*(c+c.swapaxes(1,2)))
        H.append(.5*(h+h.T))
        As.append(A)
    return np.stack(C),np.stack(H),np.stack(As)


def train(p,P,seed,t):
    s=p.s
    p.endpoints=[]
    p._rrs_support=P
    s.update(weight_steps={},training_records=[],client_states={k:dict(m=[]) for k in range(10)})
    try:
        for j in range(5):
            guard()
            assert s['phase']=='round_start' and s['round']==j
            p.step()
            for k,g in enumerate(P):
                assert s['phase']=='clients' and s['next_client']==k
                p.step()
                rec=s['training_records'][-1]
                assert rec['round']==j and rec['client']==k and rec['visited']==len(g)*5
                assert rec['steps']==5*((len(g)+15)//16)
            assert s['phase']=='local_done' and s['sizes']==list(map(len,P))
            if j<4:
                p.step()
            log('round',seed,t,j+1,'clients',len(s['training_records']),'peak',torch.cuda.max_memory_allocated())
    finally:
        p._rrs_support=None
    assert len(p.endpoints)==10 and len(s['training_records'])==50


def solve(p,seed,t,inputs):
    C,H,A=inputs
    s=p.s
    local=torch.stack(p.endpoints).numpy()
    origin=torch.stack([b.detach().cpu() for b in p.model.b_parameters()]).numpy()
    F=torch.stack(s['agg_B']).numpy()
    rng=np.random.default_rng(2026122910+100*seed+t)
    permutations={'W':list(range(10))}
    for arm in ARMS[2:]:
        while True:
            ix=rng.permutation(10)
            if (ix!=np.arange(10)).all() and ix.tolist() not in permutations.values():
                permutations[arm]=ix.tolist()
                break
    heads={'F':F}
    audit={}
    for arm,ix in permutations.items():
        guard()
        heads[arm],summary,_=matrix.fuse(origin,local,F,s['sizes'],C[:,ix],H,A)
        audit[arm]=dict(permutation=ix,**summary)
    return heads,audit


def flows(base,alt,y,nold,sizes):
    def classify(scores):
        return np.where(scores.argmax(1)==y,0,
                        np.where(scores[:,nold:].argmax(1)+nold==y,1,2))
    coded=3*classify(base)+classify(alt)
    def count(x):
        a=np.bincount(x,minlength=9)
        return {i+j:int(n) for i,row in zip('HJI',a.reshape(3,3)) for j,n in zip('HJI',row)}
    parts=np.split(coded,np.cumsum(sizes)[:-1])
    assert list(map(len,parts))==sizes
    return dict(n=len(y),**count(coded),by_client=list(map(count,parts)))


@torch.no_grad()
def score(p,t,seed,prev,mu,pre,groups,heads):
    P,Q,V=groups
    cut=20*(t-1)
    scores={'Q':{},'V':{}}
    ys={}
    with observe(p.model):
        for arm,B in heads.items():
            guard()
            for b,src in zip(p.model.b_parameters(),torch.from_numpy(B),strict=True):
                b.copy_(src)
            post=[features(p,0,ids) for ids in P]
            packets=packed(p,pre,post,t)
            updated,centers,(_, (T,_))=worker.actual(packets,pre,post,prev,mu,20)
            count=int(updated['counts'].sum())
            assert count==int(prev['counts'].sum())+sum(map(len,P))
            _,w,b=lda(centers,updated['scatter'],count)
            if arm=='F':
                S=T@prev['scatter'].to(T)@T.T/prev['counts'].sum().item()
                geom=[a.detach().cpu().double().numpy() for a in (centers,S,w,b)]
            for key,split in [('Q',Q),('V',V)]:
                ids=sum(split,[])
                z,y=features(p,0,ids)
                assert y.tolist()==[p.manifest['labels']['train'][i] for i in ids]
                assert (y>=cut).all() and (y<cut+20).all()
                vals=linear(z.cuda().float(),w.cuda().float(),b.cuda().float())
                assert torch.isfinite(vals).all()
                scores[key][arm]=vals.double().cpu().numpy()
                ys[key]=y.numpy()
            log('readout',seed,t,arm)
    results={}
    for key,split in [('Q',Q),('V',V)]:
        x=scores[key]
        results[key]={a:flows(x['F'],v,ys[key],cut,list(map(len,split))) for a,v in x.items()}
    x=scores['Q']
    checks=gate.run(x['F'],ys['Q'],{a:x[a] for a in ARMS[1:]},*geom,cut)
    for a,d in checks.items():
        assert d['U']==results['Q'][a]['JH']
        assert d['shared_fixed_cap']<=d['yes']+d['maybe']<=d['cap']<=d['U']
    return results,checks


def trial(anchor,seed,t,state,mu):
    name=f'point_{seed}_{t}.json'
    if (ROOT/name).exists():
        doc=json.loads((ROOT/name).read_text())
        assert (doc['seed'],doc['stage'])==(seed,t) and tuple(doc['flows']['V'])==ARMS
        log('reuse',seed,t)
        return
    start=time.monotonic()
    p=copy.copy(anchor)
    p.s=copy.deepcopy(anchor.s)
    p.model=copy.deepcopy(anchor.model)
    p.keep,p.tokens,p.packets=True,[],{}
    P,Q,V=groups(p,seed,t)
    sizes={k:list(map(len,group)) for k,group in zip('PQV',(P,Q,V))}
    log('split',seed,t,{k:sum(v) for k,v in sizes.items()})
    n=202612290+100*seed+t
    torch.manual_seed(n)
    random.seed(n)
    np.random.seed(n)
    with patch.object(route,'split_support_query',return_value=(P,[[] for _ in P])):
        p.initialize_task()
    assert p.s['stats_records'][-1]['samples']==sum(sizes['P'])
    assert p.tokens==[n*p.model.backbone.patch_embed.num_patches for n in sizes['P']]
    assert all(not b.count_nonzero() for b in p.model.b_parameters())
    inputs=grams(p,t)
    with observe(p.model):
        pre=[features(p,0,ids) for ids in P]
    train(p,P,seed,t)
    heads,audit=solve(p,seed,t,inputs)
    results,checks=score(p,t,seed,state,mu,pre,(P,Q,V),heads)
    assert p.accesses['test_loaded']==0
    save(name,dict(seed=seed,stage=t,sizes=sizes,solver=audit,flows=results,gate=checks,
                   visits=sum(rec['visited'] for rec in p.s['training_records']),
                   seconds=round(time.monotonic()-start,2),peak=torch.cuda.max_memory_allocated()))
    log('point',seed,t,'Q',checks['W'],'V',results['V']['W']['JH'],results['V']['W']['HJ'],guard())


def run(seed):
    end=f'end_{seed}.json'
    if (ROOT/end).exists():
        assert all((ROOT/f'point_{seed}_{t}.json').is_file() for t in STAGES)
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
        if t in STAGES:
            trial(p,seed,t,state,mu)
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
    assert p.accesses['test_loaded']==0
    check=engine.verify_end(p,state,mu,seed)
    save(end,dict(bases=bases,**check))
    worker.PIXELS.clear()
    log('verified',seed,check,guard())


if __name__=='__main__':
    assert torch.cuda.device_count()==1
    setup()
    engine.Runner=Runner
    matrix.check()
    log('ready',torch.cuda.get_device_name(),guard())
    for i in (0,1,2):
        run(i)
        gc.collect()
    save('complete.json',dict(points=9,used=guard(),peak=torch.cuda.max_memory_allocated()))
    log('complete')
