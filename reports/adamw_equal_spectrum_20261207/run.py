"""Single intervention on each current AdamW proposal in the frozen RRS basis."""
import csv
import json
import math
import os
from pathlib import Path

import torch
from torch.nn.functional import linear

from fcl.checkpoint import restore_rng
from research.adamw_combined.pilot import AdamAdapter
from research.adamw_t10.storage import write
from research.head_regmean.pilot import observe
from research.stat_ablation.oat import lda
from research.stat_ablation.oat_oracle import accuracy
from research.stat_ablation.runtime import build, setup
from research.stat_ablation.statistics import merge
from reports.client_ssb_t10_20261206.run import Pilot as PriorPilot, net_step
from reports.transport_width_20261206.replay import choose_weights, fit, nested_basis


def weight_norm(batch, gram):
    return ((batch @ gram)*batch).sum((1,2)).clamp_min(0).sqrt()


def flatten_step(d, gram):
    cov=d.transpose(1,2)@d
    eig,v=torch.linalg.eigh(cov)
    singular=eig.clamp_min(0).sqrt()
    keep=singular > (max(d.shape[1:])*torch.finfo(torch.float32).eps)*singular[:,-1:]
    inverse=torch.where(keep,singular.clamp_min(1e-300).reciprocal(),0.)
    polar=d@((v*inverse[:,None,:])@v.transpose(1,2))
    target=weight_norm(d,gram)
    scale=target/weight_norm(polar,gram).clamp_min(1e-300)
    return polar*scale[:,None,None],target,keep.sum(1)


def selfcheck():
    d=torch.diag(torch.tensor([4.,3.,0.],device='cuda',dtype=torch.double))
    x=torch.stack((d,0*d))
    gram=torch.eye(3,device='cuda',dtype=torch.double).expand(2,-1,-1)
    flat,n,rank=flatten_step(x,gram)
    assert rank.tolist()==[2,0] and torch.allclose(flat[0],torch.diag(d.new_tensor([5/2**.5,5/2**.5,0])))
    assert flat[1].count_nonzero()==0 and torch.allclose(weight_norm(flat,gram),n)


class EqualStep(AdamAdapter):
    def __init__(self, parameters, pilot):
        self.params=list(parameters)
        super().__init__(self.params)
        self.pilot=pilot
        a=torch.stack([adapter.A for adapter in pilot.model.adapters.values()]).double()
        self.gram=(a@a.transpose(1,2)).repeat_interleave(2,0)
        assert (self.gram-torch.eye(32,device=a.device)).abs().max()<2e-5
        assert all(p is v for p,v in zip(self.params,(v for a in pilot.model.adapters.values() for v in (a.Bq,a.Bv)),strict=True))

    @torch.no_grad()
    def step(self,lr):
        before=torch.stack(self.params).double()
        super().step(lr)
        d=torch.stack(self.params).double()-before
        flat,target,ranks=flatten_step(d,self.gram)
        after=(before+flat).float()
        actual=weight_norm(after.double()-before,self.gram)
        error=(actual-target).abs()
        tol=2e-6*target+4*torch.finfo(torch.float32).eps*(before.norm(dim=(1,2))+target)
        if not (error<=tol).all() or not torch.isfinite(after).all():
            raise ArithmeticError('Per-matrix write norm failed')
        torch._foreach_copy_(self.params,list(after.unbind()))
        s=self.pilot.s
        rec=s['weight_steps'].setdefault(s['task']+1,dict(n=0,matrices=0,positive=0,rank_sum=0,
                          target_sum=0.,actual_sum=0.,max_abs=0.))
        rec['n']+=1
        rec['matrices']+=len(self.params)
        rec['positive']+=int((ranks>0).sum())
        rec['rank_sum']+=int(ranks.sum())
        rec['target_sum']+=float(target.norm())
        rec['actual_sum']+=float(actual.norm())
        rec['max_abs']=max(rec['max_abs'],float(error.max()))


def classify(z,y,w,b,cut):
    scores=linear(z.cuda(),w.float().cuda(),b.float().cuda()).cpu()
    pred=scores.argmax(1)
    old=y<cut
    return dict(samples=len(y),hits=int((pred==y).sum()),old_n=int(old.sum()),new_n=int((~old).sum()),
           old_hits=int(((pred==y)&old).sum()),new_hits=int(((pred==y)&~old).sum()),
           old_within_hits=int((scores[old,:cut].argmax(1)==y[old]).sum()) if cut else 0,
           old_to_new=int((old&(pred>=cut)).sum()),new_to_old=int((~old&(pred<cut)).sum()))


class Pilot(PriorPilot):
    def adapter_optimizer(self,parameters,state):
        return EqualStep(parameters,self)

    def score(self):
        # Prior scorer advances the OAT64 centers. Reuse the same evaluation features.
        self.keep_test=True
        ref=super().oat_score()
        self.keep_test=False
        full=self.s['stat_branches']['full']
        _,w,b=lda(self.s['oat_means'],full['scatter'],full['counts'].sum())
        result=classify(*self.test_cache,w,b,20*self.s['task'])
        del self.test_cache
        assert all(result[k]==v for k,v in ref.items())
        return result

    def evaluation_features(self,old_only=False):
        data=super().evaluation_features(old_only)
        if getattr(self,'keep_test',False):
            self.test_cache=data
        return data


@torch.no_grad()
def baseline(p,ref):
    basis=nested_basis()
    state=means=None
    rows={}
    for t in range(1,11):
        data=torch.load(Path(os.environ['CACHE'])/f'cache{t:02}.pt',weights_only=True,mmap=True,map_location='cpu')
        prev=state
        state,_,_,_=merge(data['packets'],prev,p.R,mode='full')
        if t==1:
            means=state['means']
        else:
            pairs=[]
            for (x,y),(z,actual) in zip(data['older'],data['groups'][-1],strict=True):
                assert torch.equal(y,actual)
                pairs.append((x.double(),z.double()-x.double()))
            weights,band,_=choose_weights(pairs,prev)
            trans,offset=fit(pairs,basis,None if math.isinf(band) else weights)[0][64]
            means=torch.cat((means@trans.T+offset,state['means'][-20:]))
        _,w,b=lda(means,state['scatter'],state['counts'].sum())
        rows[t]=classify(*data['test'],w,b,20*(t-1))
        assert all(rows[t][k]==int(ref[t][k]) for k in ('samples','hits','old_n','new_n','old_hits','new_hits'))
    return rows


def main():
    setup()
    selfcheck()
    lane=Path.cwd()
    source=Path(os.environ['STUDY_ROOT'])/'src/runs/rrs_shared'
    p=build(json.loads((lane.parent/'clock.json').read_text()),pilot_class=Pilot)
    with (lane.parent/'reference.csv').open() as f:
        ref={int(r['task']):r for r in csv.DictReader(f) if int(r['seed'])==p.cfg['seed'] and r['arm']=='oat64'}
    p.out=lane
    os.environ['STUDY_ROOT']=str(lane)
    p.identity=dict(p.identity,method='adamw_equal_spectrum')
    assert p.cfg['lr']==.0002 and p.cfg['route']['optimizer']=='adamw' and p.cfg['route']['mode']=='rrs'
    if (lane/'latest.pt').exists():
        p.restore()
    else:
        refs=baseline(p,ref)
        cp=torch.load(source/'T1.pt',map_location='cpu',weights_only=False)
        assert cp['config']==p.cfg and all(cp['identity'][k]==v for k,v in p.identity.items() if k!='method')
        p.model.add_head(20)
        p.model.load_state_dict(cp['model'],strict=True)
        for i,a in p.model.adapters.items():
            a.merged=cp['merged_flags'][i]
            assert a.merged
        p.s=cp['state']
        assert (p.s['task'],p.s['phase'],p.s['merges'])==(1,'task_start',[0])
        restore_rng(cp['rng'])
        del cp
        counts=accuracy(torch.tensor(p.s['stages'][0]['branch_readouts']['full']['confusion']),20)
        assert all(v==refs[1][k] for k,v in counts.items())
        p.s.update(weight_steps={},oat_means=p.s['stat_branches']['full']['means'],scores={1:refs[1]},baseline=refs)
        p.save()
        print('Reference and T1 verified',p.cfg['seed'],flush=True)
    def record(t):
        counts=p.s['scores'][t]
        base=p.s['baseline'][t]
        assert all(counts[k]==base[k] for k in ('samples','new_n','old_n'))
        steps=p.s['weight_steps'].get(t)
        if t>1:
            visits=[r for r in p.s['training_records'] if r['task']==t-1]
            groups=[g for g in p.manifest['partitions']['train'][t-1] if g]
            assert sum(r['visited'] for r in visits)==25*sum(map(len,groups))
            assert steps['n']==sum(r['steps'] for r in visits)==25*sum(math.ceil(len(g)/16) for g in groups)
            assert steps['matrices']==steps['n']*24
        path=f'factors_{t:02}.pt'
        write(lane,lane/f'stage{t:02}.json',dict(seed=p.cfg['seed'],task=t,adamw=base,equal=counts,
            diagnostic=steps,adamw_net=net_step(source/path),equal_net=net_step((lane if t>1 else source)/path)))
    for t in sorted(p.s['history'].committed):
        if not (lane/f'stage{t+1:02}.json').exists():
            record(t+1)
    while p.s['phase']!='complete':
        old=p.s['phase']
        t=p.s['task']+1
        if old=='ready_evaluation':
            with observe(p.model):
                p.s['scores'][t]=p.score()
        p.step()
        if old=='committed':
            p.restore()
            assert p.s['history'].committed==set(range(t))
            record(t)
            print('Completed',t,p.s['scores'][t],flush=True)
    print('Complete',flush=True)


if __name__=='__main__':
    main()
