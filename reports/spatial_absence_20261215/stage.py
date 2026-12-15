"""Frozen training-side data acquisition. No access to test images."""
import copy
import json
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

if not (Path(__file__).resolve().parent/'run.py').exists():
    sys.path.insert(1,str(Path(__file__).resolve().parents[1]/'one_round_20261213'))
import run as prior
from run import (ROOT, guard, log, reset, check_ref, rng_state, load, train,
                 factor_path, advance_archive, split_support_query)

TARGETS = (3, 6)
FOLDS = (tuple(range(3)), tuple(range(3,6)), tuple(range(6,10)))
ARMS = ('F','L','H','E','O')
POINTS = tuple((seed,t) for seed in (0,1) for t in TARGETS)


def save(value, dest):
    guard()
    tmp = dest.with_suffix('.tmp')
    torch.save(value, tmp)
    os.replace(tmp,dest)
    guard()


class Capture(prior.Runner):
    def local_gram(self,k):
        assert self.s['round']==0 and len(self.snapshots)==k
        self.snapshots.append(torch.stack([b.detach() for b in self.model.b_parameters()]).cpu())
        return super().local_gram(k)


def combine(local,sizes,group):
    total = sum(sizes[k] for k in group)
    out = torch.zeros_like(local[0])
    for k in group:
        for a,b in zip(out,local[k],strict=True):
            a.add_(b,alpha=sizes[k]/total)
    return out


@torch.no_grad()
def install(p,x):
    for b,part in zip(p.model.b_parameters(),x,strict=True):
        assert b.shape==part.shape and part.dtype==torch.float32
        b.copy_(part)


def geometry(p):
    a,h=[],[]
    for name,adapter in p.model.adapters.items():
        m = adapter.A.detach().cpu().double()
        gram = m @ p.s['history'].raw[name].cpu().double() @ m.T
        a.extend([m@m.T]*2)
        h.extend([.5*(gram+gram.T)]*2)
    return torch.stack(a),torch.stack(h)


def operators(x,aa,history):
    val,vec=torch.linalg.eigh(history)
    j=torch.arange(32)
    def norm(y,mat):
        return ((y@mat)*y).sum((1,2))
    ref=norm(x.double(),aa).sqrt()
    assert ref.min()>0
    for arm in ARMS:
        if arm=='F':
            y=x
        else:
            hi={'L':j<16, 'H':j>=16, 'E':j%2==0, 'O':j%2==1}[arm]
            g=.5+hi.double()
            up=((x.double()@vec)*g)@vec.transpose(1,2)
            y=(up*(ref/norm(up,aa).sqrt())[:,None,None]).float()
        actual=norm(y.double(),aa).sqrt()
        error=float((actual/ref-1).abs().max())
        assert torch.isfinite(y).all() and error<=1.e-5
        yield arm,y,dict(weight_norm=float(actual.norm()),block_error=error,
                         history=float(norm(y.double(),history).sum()))


@torch.no_grad()
def prepare(p,split,groups):
    # Same deterministic test transform as archived feature extraction.
    x,y=[],[]
    for ids in groups:
        for b,labels in p.loader(p.raw[split],ids,p.cfg['batch']):
            p.budget()
            x.append(p.test_tf(b.to(p.device)))
            y.append(labels.cpu())
    x,y=torch.cat(x),torch.cat(y)
    assert y.tolist()==[p.manifest['labels']['train' if not split else 'test'][i] for ids in groups for i in ids]
    return x,y


@torch.no_grad()
def embed(p,x):
    p.model.eval()
    outputs=[]
    for b in x.split(64):
        p.budget()
        outputs.append(F.normalize(p.model.backbone.forward_features(b)[:,0],dim=1).cpu())
    z=torch.cat(outputs)
    assert torch.isfinite(z).all() and z.shape==(len(x),768)
    return z


def trial(p,seed,t,prev,means,ref):
    key=f'{seed}_{t}'
    dest=ROOT/f'data_{key}.pt'
    if dest.exists():
        return
    support,val=split_support_query(p.manifest,t-1,10,20,76103)
    sizes=list(map(len,support))
    ids=[i for row in list(support)+list(val) for i in row]
    assert len(set(ids))==len(ids) and sorted(ids)==sorted(p.ids('train',t-1))
    assert sum(sizes)==p.s['stats_records'][-1]['samples'] and min(sizes)>0
    aa,history=geometry(p)
    original_head=p.model.rows[-1].detach().clone()
    p.snapshots=[]
    part=ROOT/f'local_{key}.pt'
    if not part.exists():
        log('first round',key,sizes,guard())
        reset(seed,t)
        records,stats,_=train(p,support,original_head,rng_state())
        local=torch.stack(p.snapshots)
        fed=torch.stack([v.detach().cpu() for v in p.model.b_parameters()])
        assert torch.equal(fed,combine(local,sizes,range(10)))
        save(dict(local=local,steps=stats['n'],sizes=sizes),part)
    payload=torch.load(part,map_location='cpu',weights_only=True)
    local=payload['local']
    assert payload['sizes']==sizes and local.shape==(10,24,768,32)
    log('updates ready',key,payload['steps'],guard())
    p.model.eval()
    install(p,torch.zeros_like(local[0]))
    x,y=prepare(p,0,list(support)+list(val))
    z0=embed(p,x)
    post,controls,banks={},{},{}
    for g,unit in enumerate((*FOLDS,tuple(range(10)))):
        b=combine(local,sizes,unit)
        for arm,update,diag in operators(b,aa,history):
            guard()
            install(p,update)
            post[g,arm]=embed(p,x)
            controls[g,arm]=diag
            if g==3:
                banks[arm]=update
        log('probes',key,g,guard())
    assert p.accesses['test_loaded']==0 and not p.model.training
    saved={k:prev[k].double().cpu() for k in ('counts','means','scatter')}
    save(dict(seed=seed,t=t,pre=z0,post=post,y=y,sizes=sizes,validation=list(map(len,val)),
              history=saved,means=means.double().cpu(),controls=controls,banks=banks,
              checks=dict(**ref,steps=payload['steps'],visits=sum(sizes)*5,train_n=sum(sizes),
                          val_n=sum(map(len,val)),test_loaded=0,
                          peak_memory=torch.cuda.max_memory_allocated())),dest)
    log('features committed',key,guard())


def run(seed):
    if all((ROOT/f'data_{seed}_{t}.pt').exists() for t in TARGETS):
        return
    p,prev,means=load(seed)
    assert isinstance(p,Capture)
    for t in range(2,max(TARGETS)+1):
        guard()
        p.collect_packets=False
        p.packets,p.ridge={},{}
        p.s.update(task=t-1,round=0,phase='task_start',stat_branches={'full':prev},unified_stats=prev)
        reset(seed,t)
        p.initialize_task()
        path=factor_path(2+seed,t)
        receipt=json.loads(path.with_name(f'stage{t:02d}.json').read_text())
        assert receipt['seed']==seed and receipt['task']==t and 'equal' in receipt
        payload=torch.load(path,map_location='cpu',weights_only=True)
        assert payload['task']==t and len(payload['layers'])==12
        ref=check_ref(p,payload)
        log('basis',seed,t,ref)
        if t in TARGETS:
            anchor=p.model
            p.model=copy.deepcopy(anchor)
            try:
                trial(p,seed,t,prev,means,ref)
            finally:
                p.model=anchor
        if t<max(TARGETS):
            prev,means=advance_archive(p,t,payload,prev,means)
            log('restored',seed,t)
    assert not p.accesses['test_loaded']


if __name__=='__main__':
    assert __debug__ and torch.cuda.device_count()==1
    prior.TARGETS=TARGETS
    prior.Runner=Capture
    prior.setup()
    prior.selfcheck()
    for s in (0,1):
        log('opening',s,guard())
        run(s)
        torch.cuda.empty_cache()
    log('complete',guard())
