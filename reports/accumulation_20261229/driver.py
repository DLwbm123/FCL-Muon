"""Same-trajectory five-round readouts. Only FedAvg goes to the next round."""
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
import geometry
import matrix
import worker
from engine import Pilot, log, observe, packed, features
from limits import ROOT, guard, save
from research.aggregation_utility.pilot import split_indices
from research.stat_ablation.runtime import setup
from research.stat_ablation.oat import lda
from research.route_compare_20261102 import pilot as route

STAGES = (3,6,8)
SHUFFLES = ('X1','X2','X3','X4')
ARMS = ('FF','FW','Early','Late','Last','Norm','Cal',*SHUFFLES,'G125','G150','G200')


class Runner(engine.Runner):
    # Use the archived equal-spectrum client for all rounds. The parent engine's
    # alternative optimizer and its single-round step are never invoked.
    adapter_optimizer = Pilot.adapter_optimizer
    step = Pilot.step

    def local_gram(self,k):
        if 0<=self.s['round']<5:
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


def permutations(seed,t):
    rng=np.random.default_rng(2026122910+100*seed+t)
    out={'W':list(range(10))}
    for arm in SHUFFLES:
        while True:
            ix=rng.permutation(10)
            if (ix!=np.arange(10)).all() and ix.tolist() not in out.values():
                out[arm]=ix.tolist()
                break
    return out


def server(p,inputs,perm):
    C,H,A=inputs
    origin=torch.stack([a.detach().cpu() for a in p.model.b_parameters()]).numpy()
    local=torch.stack(p.endpoints).numpy()
    fed=torch.stack(p.s['agg_B']).numpy()
    solutions,diagnostics={},{}
    for arm,ix in perm.items():
        guard()
        value,metrics,_=matrix.fuse(origin,local,fed,p.s['sizes'],C[:,ix],H,A)
        solutions[arm]=value
        diagnostics[arm]=metrics
    return origin,local,fed,solutions,diagnostics


def verify_cumulative(inputs,sizes,perm,summed,estimates):
    C,H,A=inputs
    p=np.asarray(sizes,dtype=float)/sum(sizes)
    def check(x,y):
        diff=float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-14))
        assert np.isfinite(diff) and diff<=1e-5,diff
        return diff
    errors={'F':check(np.einsum('k,klij->lij',p,summed),estimates['F'])}
    for a,ix in perm.items():
        pred=np.stack([matrix.regression(p,summed[:,j],C[j//2,ix])[0] for j in range(24)])
        errors[a]=check(pred,estimates[a])
    return errors


def train(p,P,seed,t,inputs,tag,perm):
    path=ROOT/(tag+'.npz')
    meta=ROOT/(tag+'.json')
    if path.is_file() and meta.is_file():
        rec=json.loads(meta.read_text())
        assert rec['perm']==perm and rec['sizes']==list(map(len,P)) and len(rec['rounds'])==5
        with np.load(path,allow_pickle=False) as loaded:
            assert np.array_equal(loaded['A'],inputs[2])
            arrays={key:loaded[key] for key in loaded.files}
        log('resume factors',seed,t)
        return arrays,rec
    s=p.s
    p._rrs_support=P
    s.update(weight_steps={},training_records=[],client_states={k:dict(m=[]) for k in range(10)})
    audit=[]
    residuals=[]
    shuf=np.zeros((4,24,768,32),dtype=np.float64)
    summed=np.zeros((10,24,768,32),dtype=np.float64)
    try:
        for j in range(5):
            guard()
            assert s['phase']=='round_start' and s['round']==j
            p.endpoints=[]
            p.step()
            for k,g in enumerate(P):
                assert s['phase']=='clients' and s['next_client']==k
                p.step()
                rec=s['training_records'][-1]
                assert rec['round']==j and rec['client']==k and rec['visited']==len(g)*5
                assert rec['steps']==5*((len(g)+15)//16)
            assert len(p.endpoints)==10 and s['phase']=='local_done' and s['sizes']==list(map(len,P))
            origin,local,fed,out,stats=server(p,inputs,perm)
            if j==0:
                assert not origin.any()
                first_f,first_w=fed.copy(),out['W'].copy()
            else:
                assert np.array_equal(origin,previous)
            audit.append(stats)
            summed+=local.astype(np.float64)-origin
            residuals.append(out['W'].astype(np.float64)-fed)
            for i,k in enumerate(SHUFFLES):
                shuf[i]+=out[k].astype(np.float64)-fed
            previous=fed.copy()
            if j<4:
                p.step()
            log('round',seed,t,j+1,'clients',len(s['training_records']),'peak',torch.cuda.max_memory_allocated())
    finally:
        p._rrs_support=None
    assert len(s['training_records'])==50
    f=fed.astype(np.float64)
    residuals=np.stack(residuals)
    estimates={a:f+shuf[i] for i,a in enumerate(SHUFFLES)}
    estimates.update(F=f,W=f+residuals.sum(0))
    errors=verify_cumulative(inputs,s['sizes'],perm,summed,estimates)
    arrays=dict(f=f,residuals=residuals,shuffled=shuf,A=inputs[2],first_f=first_f,first_w=first_w,last=out['W'])
    rec=dict(perm=perm,sizes=s['sizes'],rounds=audit,errors=errors,
             visits=sum(x['visited'] for x in s['training_records']))
    guard()
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as h:
        np.savez(h,**arrays)
    tmp.replace(path)
    save(meta.name,rec)
    return arrays,rec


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


def status(z,y,cut):
    return np.where(z.argmax(1)==y,0,np.where(z[:,cut:].argmax(1)+cut==y,1,2))


def retained(scores,y,cut):
    first,teacher,ff,fw=[status(scores[k],y,cut) for k in ['F1','W1','FF','FW']]
    target=(first==1)&(teacher==0)
    n=np.bincount((3*ff+fw)[target],minlength=9).reshape(3,3)
    return dict(total=int(target.sum()),**{a+b:int(n[i,j]) for i,a in enumerate('HJI')
                                               for j,b in enumerate('HJI')})


@torch.no_grad()
def evaluate(p,t,seed,prev,mu,pre,groups,arms,scales):
    P,Q,V=groups
    cut=20*(t-1)
    classifiers={}
    results={}
    track={}
    first={}
    original=[b.detach().clone() for b in p.model.b_parameters()]
    with observe(p.model):
        try:
            for key,split in [('Q',Q),('V',V)]:
                ids=sum(split,[])
                labels=np.asarray([p.manifest['labels']['train'][i] for i in ids])
                assert labels.min()>=cut and labels.max()<cut+20
                scores={}
                for arm,B in arms.items():
                    guard()
                    for b,src in zip(p.model.b_parameters(),torch.from_numpy(B),strict=True):
                        b.copy_(src)
                    if key=='Q':
                        post=[features(p,0,g) for g in P]
                        packets=packed(p,pre,post,t)
                        updated,centers,_=worker.actual(packets,pre,post,prev,mu,20)
                        count=int(updated['counts'].sum())
                        assert count==int(prev['counts'].sum())+sum(map(len,P))
                        _,w,bias=lda(centers,updated['scatter'],count)
                        classifiers[arm]=(w.cuda().float(),bias.cuda().float())
                    z,y=features(p,0,ids)
                    assert np.array_equal(y.numpy(),labels)
                    vals=linear(z.cuda().float(),*classifiers[arm])
                    assert torch.isfinite(vals).all()
                    scores[arm]=vals.cpu().numpy()
                    if key=='Q':
                        log('readout',seed,t,arm)
                if key=='Q':
                    hits={a:int((scores[a].argmax(1)==labels).sum()) for a in [*scales,'FW']}
                    chosen=min(scales,key=lambda a:(abs(hits[a]-hits['FW']),scales[a]))
                    lock=dict(chosen=chosen,beta=scales[chosen],scales=scales,hits=hits,
                              gap=hits[chosen]-hits['FW'])
                    file=f'lock_{seed}_{t}.json'
                    if (ROOT/file).exists():
                        assert lock==json.loads((ROOT/file).read_text())
                    else:
                        save(file,lock)
                    log('locked',seed,t,chosen)
                scores['Cal']=scores[chosen]
                sizes=list(map(len,split))
                results[key]={a:flows(scores['FF'],scores[a],labels,cut,sizes) for a in ARMS}
                first[key]=flows(scores['F1'],scores['W1'],labels,cut,sizes)
                track[key]=retained(scores,labels,cut)
                assert track[key]['total']==first[key]['JH']
        finally:
            for b,v in zip(p.model.b_parameters(),original,strict=True):
                b.copy_(v)
    return results,first,track,lock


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
    perm=permutations(seed,t)
    arrays,rec=train(p,P,seed,t,inputs,f'cache_{seed}_{t}',perm)
    heads,geo=geometry.construct(arrays['f'],arrays['residuals'],arrays['shuffled'],arrays['A'])
    assert set(heads)==set(ARMS)-{'Cal'}
    heads={k:np.asarray(v,dtype=np.float32) for k,v in heads.items()}
    assert np.array_equal(heads['FF'],arrays['f']) and np.array_equal(heads['Last'],arrays['last'])
    heads.update(F1=arrays['first_f'],W1=arrays['first_w'])
    scales=dict(FF=1.,G125=1.25,G150=1.5,G200=2.,Norm=float(geo['s']))
    results,first,track,lock=evaluate(p,t,seed,state,mu,pre,(P,Q,V),heads,scales)
    assert p.accesses['test_loaded']==0
    ref=json.loads((ROOT/f'ref_{seed}_{t}.json').read_text())
    assert sizes==ref['sizes'] and rec['visits']==ref['visits']
    assert perm=={k:r['permutation'] for k,r in ref['solver'].items()}
    for group in ('Q','V'):
        for arm,old in [('FF','F'),('Last','W')]:
            assert results[group][arm]==ref['flows'][group][old],('reference mismatch',seed,t,group,arm)
    save(name,dict(seed=seed,stage=t,sizes=sizes,solver=rec,flows=results,geometry=geo,first=first,
                   retained=track,lock=lock,reference_verified=True,test_loaded=0,
                   seconds=round(time.monotonic()-start,2),peak=torch.cuda.max_memory_allocated()))
    z=results['V']['FW']
    log('point',seed,t,'V',z['JH'],z['HJ'],'Q',results['Q']['FW']['JH'],guard())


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
