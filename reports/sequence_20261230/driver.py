"""Paired readouts on a shared, continuously trained FedAvg carrier."""
import gc
import json
import os
from pathlib import Path
from unittest.mock import patch
import random
import time

import numpy as np
import torch
from torch.nn.functional import linear

import engine
import geometry
import worker
import previous as base
import previous_step as stage
from limits import ROOT, guard, save
from engine import log, packed, features, observe
from research.stat_ablation.oat import lda
from research.stat_ablation.runtime import setup
from research.route_compare_20261102 import pilot as route


from research.adamw_combined.pilot import AdamAdapter
from research.stat_ablation.runtime import build
from research.stat_ablation.statistics import merge
from research.route_compare_20261102.pilot import split_support_query
from research.rrs_compression.codec import encode,decode


class Runner(base.Runner):
    def adapter_optimizer(self,parameters,state):
        if self.s['task']==0:
            return AdamAdapter(parameters)
        return super().adapter_optimizer(parameters,state)

    def aggregate_rrs_client(self,totals,statistics,client):
        n=len(self.ids('train',self.s['task'],client))*self.model.backbone.patch_embed.num_patches
        assert n>0 and all(a.tokens==n for a in self.model.adapters.values())
        self.tokens.append(n)
        for name,stat in statistics.items():
            self.budget()
            payload=encode(stat,rank=64,mode='lowrank_diag')
            decoded,_=decode(payload)
            self.sent+=len(payload)
            totals[name]+=decoded
            self.packets.setdefault(name,[]).append(decoded)


def load(seed):
    # Construct a clean pretrained backbone. No T1 trained checkpoint.
    source=Path(os.environ[f'BASE{seed}'])
    os.environ.update(STUDY_ROOT=str(source))
    clock=json.loads((ROOT/'clock.json').read_text())
    clock['deadline']-=180
    p=build(clock,pilot_class=Runner)
    p.out=ROOT
    os.environ['STUDY_ROOT']=str(ROOT)
    cfg=p.cfg
    assert cfg['seed']==seed and cfg['rank']==32 and cfg['alpha']==.05
    assert cfg['route']['mode']=='rrs' and cfg['clients']==10 and cfg['head_rank']==64
    assert cfg['route']['optimizer']=='adamw' and cfg['cosine_scale']==16
    assert cfg['task_end_statistics'] and cfg['cpt']==20 and cfg['tasks']==10
    assert cfg['lr']==.0002 and cfg['batch']==16 and cfg['rounds']==cfg['epochs']==5
    assert cfg['rrs_compression']['mode']=='lowrank_diag' and cfg['rrs_compression']['rank']==64
    assert not any(k in cfg for k in ('server_round2','server_ssb'))
    cfg['diagnostic_tasks']=[]
    assert p.s['task']==0 and len(p.s['history'].committed)==0
    worker.attach(p.raw)
    worker.Indexed.__getitem__=worker.lookup
    return p


def partition(p,seed,t):
    train,dev=split_support_query(p.manifest,t-1,10,20,20261230+100000*seed)
    for i,(x,y) in enumerate(zip(train,dev,strict=True)):
        assert x and not set(x).intersection(y) and sorted(x+y)==sorted(p.ids('train',t-1,i))
    all_train,all_dev=sum(train,[]),sum(dev,[])
    assert len(set(all_train+all_dev))==len(all_train)+len(all_dev)
    labels=p.manifest['labels']['train']
    assert set(labels[j] for j in all_train)==set(range(20*(t-1),20*t))
    assert all_dev
    assert set(labels[j] for j in all_dev)==set(range(20*(t-1),20*t))
    return train,dev


def initialize(p,seed,t,P):
    assert p.s['history'].committed==set(range(t-1)) and p._rrs_support is None
    assert t==p.s['task']+1 and p.s['phase']=='task_start'
    old_count=sum(v['samples'] for v in p.s['stats_records'] if v['kind']=='RRS')
    p.keep,p.tokens,p.packets,p.sent=True,[],{},0
    n=202612300+100*seed+t
    torch.manual_seed(n)
    random.seed(n)
    np.random.seed(n)
    if t==1:
        p._rrs_support=P
        try:
            p.initialize_task()
        finally:
            p._rrs_support=None
    else:
        with patch.object(route,'split_support_query',return_value=(P,[[] for _ in P])):
            p.initialize_task()
    assert p.s['stats_records'][-1]['samples']==sum(map(len,P))
    assert p.tokens==[len(g)*p.model.backbone.patch_embed.num_patches for g in P]
    assert all(not b.count_nonzero() for b in p.model.b_parameters())
    C,H,As=[],[],[]
    for name,layer in p.model.adapters.items():
        A=layer.A.detach().cpu().double().numpy()
        raw=torch.stack(p.packets.pop(name))
        assert torch.allclose(raw.sum(0),p.s['pending'][name],atol=1e-9,rtol=1e-10)
        c=(A @ raw.numpy() @ A.T)/np.array(p.tokens)[:,None,None]
        if old_count:
            histn=old_count*p.model.backbone.patch_embed.num_patches
            h=(A @ p.s['history'].raw[name].cpu().double().numpy() @ A.T)/histn
        else:
            h=np.zeros_like(c[0])
        C.append(.5*(c+c.swapaxes(1,2)))
        H.append(.5*(h+h.T))
        As.append(A)
    inputs=np.stack(C),np.stack(H),np.stack(As)
    with observe(p.model):
        pre=[features(p,0,g) for g in P]
    return inputs,pre


@torch.no_grad()
def commit(p,t,net,updated,mu):
    # Only the common FF state, including its P-only RRS history, is written.
    stage.install(p,net)
    for j in p.model.adapters.values():
        j.merge()
    p.s['history'].commit(t-1,p.s.pop('pending'))
    assert p.s['history'].committed==set(range(t))
    p.s.update(task=t,round=0,phase='task_start',stat_branches={'full':updated},
               unified_stats=updated,oat_means=mu,heads=[],agg_B=[],client_states={},
               sizes=[],training_records=[],grams=[],anchor_features={},next_client=0)
    p.keep,p.tokens,p.packets=False,[],{}
    p.endpoints=[]


@torch.no_grad()
def head(p,t,P,pre,state,old_mu,B):
    stage.install(p,B)
    with observe(p.model):
        post=[features(p,0,g) for g in P]
    pkt=packed(p,pre,post,t)
    if t==1:
        assert state is old_mu is None
        updated,w,bias,_=merge(pkt,None,p.R,mode='full')
        assert updated['counts'].sum()==sum(map(len,P))
        return (w.cuda().float(),bias.cuda().float()),updated,updated['means'],None,None,post
    updated,mu,((A,d),(T,b))=worker.actual(pkt,pre,post,state,old_mu,20)
    n=int(state['counts'].sum())
    total=int(updated['counts'].sum())
    assert total==n+sum(map(len,P))
    _,w,bias=lda(mu,updated['scatter'],total)
    assert len(w)==20*t and w.shape[1]==768
    within=T @ state['scatter'].to(T) @ T.T/n
    return (w.cuda().float(),bias.cuda().float()),updated,mu,within,(A,d,T,b),post


def compute(p,seed,t,P,inputs):
    arrays,rec=base.train(p,P,seed,t,inputs,f'cache_{seed}_{t}',base.permutations(seed,t))
    assert rec['sizes']==list(map(len,P)) and rec['visits']==25*sum(map(len,P))
    assert max(rec['errors'].values())<=1e-5 and len(rec['rounds'])==5
    if t==1:
        assert not inputs[1].any()
        return {'FF':arrays['f'].astype(np.float32)},rec,{'fp32_errors':{'FF':0.}}
    out,geo=geometry.construct(arrays['f'],arrays['residuals'],arrays['shuffled'],arrays['A'])
    assert max(geo['fp32_errors'].values())<=1e-5
    return {k:out[k].astype(np.float32) for k in ('FF','FW','G150','G200','X1')},rec,geo


def summarize(scores,y,cut,previous):
    # Evaluator owns all label-dependent quantities and prediction histories.
    def count(m):return int(np.count_nonzero(m))
    new=y>=cut
    old=~new
    n=count(old)
    assert not new[:n].any() and new[n:].all()
    assert n==len(previous.get('FF',[]))
    current,rows={},{}
    for k,s in scores.items():
        assert s.shape==(len(y),cut+20) and np.isfinite(s).all()
        pred=s.argmax(1)
        aligned=s.reshape(len(y),-1,20)
        centered=(aligned-aligned.mean(2,keepdims=True)).reshape(s.shape)
        hits=pred==y
        was=previous.get(k,np.zeros(0,dtype=bool))
        common=was & previous.get('FF',was)
        past=hits[:n]
        current[k]=hits
        row=dict(n=len(y),hits=count(hits),centered=count(centered.argmax(1)==y),
                 new_n=count(new),new_hits=count(new & hits),old_n=n,old_hits=count(past),
                 old_within=count(s[old,:cut].argmax(1)==y[old]) if cut else 0,
                 new_within=count(s[new,cut:].argmax(1)+cut==y[new]),
                 cross_old=count(old & (pred>=cut)),cross_new=count(new & (pred<cut)),
                 start=count(was),kept=count(was & past),lost=count(was & ~past),fixed=count(~was & past),
                 common=count(common),common_kept=count(common & past),
                 by_stage=[[count(y//20==u),count((y//20==u)&hits)] for u in range(cut//20+1)])
        assert row['old_hits']+row['new_hits']==row['hits']
        rows[k]=row
    for k,h in current.items():
        shared=previous.get(k,np.zeros(0,dtype=bool)) & previous.get('FF',np.zeros(0,dtype=bool))
        rows[k]['reference_kept']=count(shared & current['FF'][:n])
        rows[k]['won']=count(h & ~current['FF'])
        rows[k]['ceded']=count(~h & current['FF'])
        start=previous.get('FF',np.zeros(0,dtype=bool))
        rows[k]['shared_kept']=count(start & h[:n])
        rows[k]['shared_lost_cross']=count(start & (scores[k][:n].argmax(1)>=cut))
        rows[k]['shared_lost_rank']=count(start)-rows[k]['shared_kept']-rows[k]['shared_lost_cross']
        rows[k]['shared_recovered']=count(~start & h[:n])
        peer=previous.get('FW',np.zeros(0,dtype=bool))
        mask=peer & previous.get(k,peer)
        rows[k]['common_w']=count(mask)
        rows[k]['both_kept']=count(mask & h[:n])
        rows[k]['peer_kept']=count(mask & current['FW'][:n])
    return current,rows
import contrast

ENDPOINTS=('FF','FW','G150','G200','X1')
CONTROLS=('identity','shift','raw','client','shuffled','newmean')
ORDER=[*ENDPOINTS,*(a+'_cell' for a in ENDPOINTS),*('FW_'+mode for mode in CONTROLS),'FW_parallel']
PRINT=('FF','FW','FW_cell','FW_raw','G150_cell')


def learn(p,seed,t,P,pre,state,mu,prev_head,arms):
    cut=20*(t-1)
    params={}
    heads={}
    diagnostics={}
    old=tuple(x.detach().cpu().double().numpy() for x in prev_head) if cut else None
    for a,B in arms.items():
        guard()
        h,updated,centers,within,mapping,post=head(p,t,P,pre,state,mu,B)
        heads[a]=h
        if a=='FF':
            original=updated,centers
        if cut:
            models,info=contrast.fit(pre,post,old,mu.cpu().numpy(),centers[:cut].cpu().numpy(),
                                     202612301+100*seed+t-1,controls=a=='FW')
            params[a]=(old,models)
            diagnostics[a]=info
    return original,heads,diagnostics,params


@torch.no_grad()
def apply(p,t,arms,heads,params,dev_ids):
    cut=20*(t-1)
    out={}
    labels=np.asarray([p.manifest['labels']['train'][i] for i in dev_ids])
    for k,B in arms.items():
        guard()
        stage.install(p,B)
        with observe(p.model):
            x,y=features(p,0,dev_ids)
            assert np.array_equal(labels,y.numpy())
            s=linear(x.cuda().float(),*heads[k]).cpu().numpy()
        out[k]=s
        if not cut:
            return {a:s for a in ORDER},labels
        old,models=params[k]
        z=contrast.logits(old,x)
        for tag in ('cell',*CONTROLS) if k=='FW' else ('cell',):
            out[k+'_'+tag]=contrast.combine(s,contrast.transform(z,models[tag]))
        if k=='FW':
            out['FW_parallel']=contrast.combine(s,out['FF'][:,:cut])
    return out,labels


def train(seed):
    final=f'end_{seed}.json'
    if (ROOT/final).exists():
        assert all((ROOT/f'point_{seed}_{t}.json').exists() for t in range(1,11))
        return
    p=load(seed)
    train_ids,dev_ids=set(),[]
    previous={}
    state,mu,prev_head=None,None,None
    visits=0
    for t in range(1,11):
        guard()
        worker.PIXELS.clear()
        tm=time.monotonic()
        P,V=partition(p,seed,t)
        train_ids.update(sum(P,[]))
        dev_ids.extend(sum(V,[]))
        assert not train_ids.intersection(dev_ids) and len(set(dev_ids))==len(dev_ids)
        assert len(train_ids)+len(dev_ids)==sum(len(p.ids('train',j)) for j in range(t))
        log('begin',seed,t,len(train_ids),len(dev_ids),guard())
        inputs,pre=initialize(p,seed,t,P)
        arms,rec,geo=compute(p,seed,t,P,inputs)
        visits+=rec['visits']
        worker.PIXELS.clear()
        native,heads,diagnostics,params=learn(p,seed,t,P,pre,state,mu,prev_head,arms)
        nxt,centers=native
        assert int(nxt['counts'].sum())==len(train_ids)
        assert p.accesses['test_loaded']==0
        log('learned',seed,t,guard())
        pred,y=apply(p,t,arms,heads,params,dev_ids)
        assert set(pred)==set(ORDER)
        for k in pred:
            base_name=k.split('_')[0]
            if base_name in arms and base_name!=k and t>1:
                prem=pred[base_name].argmax(1)
                now=pred[k].argmax(1)
                assert np.array_equal(prem>=20*(t-1),now>=20*(t-1))
                keep=prem>=20*(t-1)
                assert np.array_equal(prem[keep],now[keep])
        previous,rows=summarize(pred,y,(t-1)*20,previous)
        del pred,y
        assert p.accesses['test_loaded']==0
        state,mu,prev_head=nxt,centers,heads['FF']
        commit(p,t,arms['FF'],state,mu)
        guard()
        name=f'point_{seed}_{t}.json'
        doc=dict(seed=seed,task=t,train_sizes=list(map(len,P)),dev_sizes=list(map(len,V)),
                 train_total=len(train_ids),dev_total=len(dev_ids),visits=rec['visits'],
                 test_loaded=0,rrs_bytes=p.sent,normal_error=max(rec['errors'].values()),
                 geometry_error=max(geo['fp32_errors'].values()),fit=diagnostics,rows=rows,
                 verified=True)
        if (ROOT/name).exists():
            old=json.loads((ROOT/name).read_text())
            assert old==doc,('restored state discrepancy',seed,t)
        else:
            save(name,doc)
        log('point',seed,t,[(a,rows[a]['hits']) for a in PRINT],round(time.monotonic()-tm),guard())
        del arms,params,pre,heads,inputs
        gc.collect()
    assert p.s['history'].committed==set(range(10))
    assert visits==25*len(train_ids)
    assert len(train_ids)+len(dev_ids)==24000
    assert p.accesses['test_loaded']==0
    save(final,dict(seed=seed,visits=visits,dev=len(dev_ids),test_loaded=0,
                    train=len(train_ids),committed=sorted(p.s['history'].committed)))
    log('verified',seed,visits,guard())


if __name__=='__main__':
    assert torch.cuda.device_count()==1
    setup()
    log('ready',torch.cuda.get_device_name(),guard())
    for seed in (0,1,2):
        train(seed)
        gc.collect()
    save('complete.json',dict(points=30,used=guard(),peak=torch.cuda.max_memory_allocated()))
    log('complete')
