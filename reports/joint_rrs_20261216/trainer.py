"""All arms use the same official round-one pilot and the same RNG state."""
import copy
import os
import time
from pathlib import Path
import torch

import engine
from engine import reset,log,dump,read,train
from fcl.checkpoint import rng_state,atomic_save
from research.adamw_combined.pilot import AdamAdapter
from steps import EqualStep,InputStep,measurements,weight_norm
from choice import basis
from limits import ROOT,guard

CONTROL = Path(os.environ['CONTROL'])
NEW = ('R','J','K','G','D')


def archived(seed,t,arm):
    assert arm in ('E','W')
    snap = torch.load(CONTROL/f'point_{seed}_{t}_{arm}.pt',map_location='cpu',weights_only=True)
    assert (snap['mode'],snap['seed'],snap['stage'])==(arm,seed,t)
    return snap


def restore(seed,t,arm):
    tag = f'{seed}_{t}_{arm}'
    snap = torch.load(ROOT/f'point_{tag}.pt',map_location='cpu',weights_only=True)
    assert (snap['mode'],snap['seed'],snap['stage'])==(arm,seed,t)
    assert snap['B'].shape==(24,768,32) and torch.isfinite(snap['B']).all()
    assert len(read(ROOT/f'writes_{tag}.csv'))==10
    return snap


class Measured:
    def __init__(self,parameters,p):
        self.params = list(parameters)
        self.opt = EqualStep(self.params,p) if p.arm=='R' else AdamAdapter(self.params)
        self.lr = 1. if p.arm=='R' else .75
        a = basis(p).double().cuda()
        self.g = (a @ a.mT).repeat_interleave(2,0)
        self.steps = []
        p.logs.append((p.s['next_client'],(p.arm,),self.steps))

    @torch.no_grad()
    def step(self,lr):
        before = torch.stack(self.params).double()
        self.opt.step(self.lr*lr)
        d = torch.stack(self.params).double()-before
        length = weight_norm(d,self.g)
        assert torch.isfinite(length).all()
        self.steps.append(float(length.sum()))


class Study(engine.Runner):
    def event(self,kind,**data):
        if kind=='RRS':
            self.jitters[data['layer']] = data['jitter']

    def adapter_optimizer(self,parameters,state):
        assert self.s['round']==0 and self.s['task']+1 in engine.STAGES
        if self.arm in 'JKG':
            return InputStep(parameters,self)
        return Measured(parameters,self)


def check_pair(point,ref,a):
    for field in ('head','cpu','cuda','sizes'):
        assert torch.equal(point[field],ref[field]),(point['mode'],field)
    assert torch.equal(point['A'],a)


def fit(p,seed,t,s,dispatch,moments):
    ref = archived(seed,t,'E')
    prior = archived(seed,t,'W')
    assert torch.equal(basis(p),ref['A']) and torch.equal(ref['head'],p.model.rows[-1].detach().cpu())
    check_pair(prior,ref,basis(p))
    assert list(map(len,s))==ref['sizes'].tolist()
    anchor = p.model
    for arm in NEW:
        guard()
        tag = f'{seed}_{t}_{arm}'
        dst = ROOT/f'point_{tag}.pt'
        if dst.exists():
            check_pair(restore(seed,t,arm),ref,dispatch[arm])
            log('recovered',tag)
            continue
        start = time.monotonic()
        p.arm = arm
        p.mode = 'W' if arm in 'JKG' else arm
        p.metrics = {'W':moments[arm].cuda()} if arm in 'JKG' else {}
        p.logs = []
        p.s.update(round=0,phase='round_start')
        p.model = copy.deepcopy(anchor)
        try:
            with torch.no_grad():
                for a,b in zip(p.model.adapters.values(),dispatch[arm],strict=True):
                    a.A.copy_(b)
            reset(seed,t)
            log('training',tag)
            initial = p.model.rows[-1].detach().cpu().clone()
            records,_,end = train(p,s,initial,rng_state())
            snap = dict(mode=arm,seed=seed,stage=t,head=initial,
                        A=basis(p),B=torch.stack(p.model.b_parameters()).detach().cpu(),
                        cpu=end['torch'],cuda=end['cuda'][0],sizes=torch.tensor(list(map(len,s))))
            assert torch.isfinite(snap['B']).all()
            check_pair(snap,ref,dispatch[arm])
            if arm in 'JKG':
                rows,_ = measurements(p,records)
                actual = [r['step_actual_sum'] for r in rows]
                norm_err = max(r['max_norm_error'] for r in rows)
                fb = sum(r['product_fallback']+r['matrices']-r['full_rank'] for r in rows)
            else:
                actual = [sum(xs) for _,_,xs in p.logs]
                if arm=='R':
                    rec = p.s['weight_steps'][t]
                    norm_err = rec['max_abs']
                    fb = rec['matrices']*32-rec['rank_sum']
                else:
                    norm_err = fb = ''
            data = [dict(seed=seed,stage=t,arm=arm,slot=k,n=r['N'],visits=r['visited'],
                         steps=r['steps'],train_loss=r['loss'],step_sum=actual[k],
                         round_max_norm_error=norm_err,round_rank_warning=fb)
                    for k,r in enumerate(records)]
            assert [k for k,_,_ in p.logs]==list(range(10))
            dump(ROOT/f'writes_{tag}.csv',data)
            atomic_save(snap,dst)
            log('saved',tag,round(time.monotonic()-start,1),sum(r['steps'] for r in records),
                'peak',torch.cuda.max_memory_allocated(),guard())
        finally:
            p.model = anchor
            p.logs,p.metrics = [],{}
