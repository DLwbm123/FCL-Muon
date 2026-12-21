"""Two conditional decisions on each complete client batch. Only the assigned one advances."""
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as fn
from fcl.checkpoint import atomic_save
from research.adamw_t10.pilot import centered_logits
from research.adamw_t10.storage import write
from research.aggregation_utility.pilot import split_indices
from research.head_regmean.pilot import observe
from research.route_compare_20261102.pilot import split_support_query
from research.stat_ablation.oat import lda
from reports.adamw_equal_spectrum_20261207.run import Pilot
from predict import readout
import worker as probes
import joint
import solver
from study import (ARM, COUNT, OUT, REFERENCE, ROOT, emit, finite, guard, init,
                   key, log, path, reference)

assert Path(probes.__file__).resolve().parent==Path(os.environ['FIRST']).resolve()
assert Path(joint.__file__).resolve().parent==Path(os.environ['BOUND']).resolve()


def decision(sp,g,reference_gains,w,name):
    # Subtracting a constant in the M objective has no effect on the maximizer.
    mean=name=='M'
    step,info,_=joint.joint(sp,g,anchored=not mean,average=w if mean else None)
    a,b,err=sp.deploy(step)
    value,geom=sp.metrics(a,b)
    pred=solver.gains(g,value)
    raw=float(w@pred if mean else min(pred-reference_gains))
    assert abs(raw-info['lower'])<=1e-5 and raw<=info['upper']+1e-5
    constant=float(w@reference_gains) if mean else 0.
    fallback=int(raw-constant < -1e-6)
    if fallback:
        a,b=sp.basis.astype('f'),sp.original
        value,geom=sp.metrics(a,b)
        pred=solver.gains(g,value)
    improvement=pred-reference_gains
    utility=float(w@improvement if mean else min(improvement))
    upper=float(info['upper']-constant)
    assert utility>=-1.01e-6 and upper>=utility-1e-5
    assert max(geom['norm_ratio'],geom['op_ratio'])<=1+1e-5
    row=dict(candidate=name,step=float(geom['norm']),fed_step=float(sp.size),
             ratio=float(geom['norm_ratio']),history_max=float(geom['op_ratio']),
             history_fro=float(geom['hist_fro_ratio']),angle=float(geom['mean_angle']),
             iterations=int(info['iterations']),solver_success=int(info['optimizer_success']),
             fallback=fallback,fp32_err=float(err),utility=utility,upper=upper,
             gap=upper-utility,minimum=float(min(improvement)),weighted=float(w@improvement))
    assert finite(list(row.values())[1:])
    return (torch.from_numpy(a),torch.from_numpy(b)),row,pred


def same_first(point):
    """Match the entire T2 first round, including decisions, across independent loads."""
    if ARM=='M':
        prev=torch.load(ROOT/'0'/'point02_1.pt',map_location='cpu',weights_only=True)
        assert torch.equal(point['local'],prev['local'])
        for name in ('D','M','F'):
            assert all(torch.equal(v,u) for v,u in zip(point[name],prev[name],strict=True))
        log('paired T2 first round exact')


class Trajectory(Pilot):
    def event(self,kind,**values):
        if kind=='RRS':
            self.s['jitter'][values['layer']]=float(values['jitter'])
        super().event(kind,**values)

    def initialize_task(self):
        s=self.s
        s.update(jitter={},endpoints=[])
        super().initialize_task()
        t=s['task']+1
        assert len(s['jitter'])==12 and self._rrs_support is None
        if t==2:
            layers=torch.load(REFERENCE/'factors_02.pt',map_location='cpu',weights_only=True)['layers']
            assert all(torch.equal(a.A.cpu(),layers[k][0]) for k,a in self.model.adapters.items())
        support,_=split_support_query(self.manifest,t-1,10,20,76103)
        assert list(map(len,support))==s['route_records'][-1]['split']['support_sizes']
        fit,q=zip(*(split_indices(g,self.manifest['labels']['train'],t-1,k,20,20261213,.25)
                    for k,g in enumerate(support)),strict=True)
        assert min(map(len,q))>0
        # Save the real task origin now, before any of the four intermediate merges.
        with observe(self.model):
            assert not any(b.count_nonzero() for b in self.model.b_parameters())
            for k in range(10):
                s['anchor_features'][k]=self._features(k)
            fixed=readout(self,fit,s['branch_anchors']['full'],s['oat_means'])
            s['fixed']=tuple(x.cpu() for x in fixed)
        s['query']=list(q)
        assert sum(len(z) for z,y in s['anchor_features'].values())==len(self.ids('train',t-1))
        log('initialized',ARM,t,'verified basis',sum(map(len,q)),guard())

    def local_gram(self,k):
        assert k==len(self.s['endpoints'])
        self.s['endpoints'].append(torch.stack([b.detach().cpu() for b in self.model.b_parameters()]))
        return super().local_gram(k)

    @torch.no_grad()
    def choose(self,t,r):
        s=self.s
        assert s['history'].committed==set(range(t-1)) and len(s['anchor_features'])==10
        assert not any(b.count_nonzero() for b in self.model.b_parameters())
        assert s['sizes']==[len(self.ids('train',t-1,k)) for k in range(10)]
        w=np.asarray(s['sizes'],dtype=float)
        w=w/w.sum()
        local=torch.stack(s['endpoints']).reshape(10,12,1536,32)
        fed=torch.stack(s['agg_B']).reshape(12,1536,32)
        avg_error=float(abs(np.einsum('k,kijl->ijl',w,local.numpy())-fed.numpy()).max())
        assert avg_error<=1e-6
        self.ridge=s['jitter']
        sp,res=probes.pools(self,fed.double().numpy())
        sp.original=fed.numpy()
        basis=torch.from_numpy(sp.basis.astype('f'))
        _,weight,bias=fixed=tuple(x.to(self.device) for x in s['fixed'])
        batches=probes.prev.prepare(self,s['query'])
        x=torch.cat([torch.cat(batch) for batch,y in batches])
        y=torch.cat([y for batch,y in batches]).to(self.device)
        assert y.min()>=20*(t-1) and y.max()<20*t
        # Use the same query order and batch boundaries for the rival and the derivative.
        lens=list(map(len,s['query']))
        parts=np.split(np.arange(len(x)),np.cumsum(lens)[:-1])
        z=torch.cat([probes.prev.embed(self,u)[0] for u in batches])
        rival=fn.linear(z.double(),weight,bias)[:,:20*(t-1)].argmax(1)
        grad=probes.gradient(self,fixed,sp.cols,x,y,rival,parts)
        g,scales=sp.objective(grad)
        ref=solver.gains(g,sp.unit(sp.f))
        assert min(scales)>0 and finite(ref)
        point=dict(F=(basis,fed),local=local)
        summary=[]
        predicted=dict(F=ref)
        for name in ('D','M'):
            point[name],row,predicted[name]=decision(sp,g,ref,w,name)
            summary.append(dict(**key(t,r),**row,avg_error=avg_error,pool_err=float(res)))
        if t==2 and r==1:
            same_first(point)
        guard()
        atomic_save(point,path(t,r))
        if r==1:
            atomic_save(s['fixed'],OUT/f'head{t:02}.pt')
        rows=[dict(**key(t,r),slot=k,train_n=int(s['sizes'][k]),query_n=lens[k],
                   scale=float(scales[k]),fed=float(ref[k]),weak=int(ref.argmin()==k),
                   floor=float(predicted['D'][k]),mean=float(predicted['M'][k])) for k in range(10)]
        emit(OUT/f'solve{t:02}_{r}.csv',summary)
        emit(OUT/f'pred{t:02}_{r}.csv',rows)
        return point[ARM],summary[0 if ARM=='D' else 1]

    def fuse(self):
        guard()
        s=self.s
        t,r=s['task']+1,s['round']+1
        before=self.accesses['test_loaded']
        with observe(self.model):
            (a,b),row=self.choose(t,r)
            assert self.accesses['test_loaded']==before
            orig=[m.A.clone() for m in self.model.adapters.values()]
            for layer,mat in zip(self.model.adapters.values(),a,strict=True):
                layer.A.copy_(mat)
            s['agg_B']=list(b.reshape(24,768,32).unbind())
            s['endpoints']=[]
        super().fuse()
        assert torch.equal(torch.stack([v.detach().cpu() for v in self.model.b_parameters()]),b.reshape(24,768,32))
        if r<5:
            for layer,mat in zip(self.model.adapters.values(),orig,strict=True):
                layer.merge()
                layer.start(mat)
        s['trajectory'][t,r]=row
        log('applied',ARM,t,r,'gap',row['gap'],'fallback',row['fallback'],guard())

    def score(self):
        # Reuse the original score path, keeping only the current labels' correctness privately.
        self.record_eval=True
        result=super().score()
        self.record_eval=False
        z,y=self.cached
        del self.cached
        s=self.s
        t=s['task']+1
        full=s['stat_branches']['full']
        _,w,b=lda(s['oat_means'],full['scatter'],full['counts'].sum())
        logits=fn.linear(z.cuda(),w.float().cuda(),b.float().cuda()).cpu()
        assert torch.isfinite(logits).all()
        new=y>=20*(t-1)
        hit=logits.argmax(1)==y
        assert int(hit.sum())==result['hits'] and int(hit[new].sum())==result['new_hits']
        assert y[new].tolist()==[self.manifest['labels']['test'][i] for i in self.ids('test',t-1)]
        result.update(new_within_hits=int((logits[new,20*(t-1):].argmax(1)+20*(t-1)==y[new]).sum()),
                      centered_hits=int((centered_logits(logits,20).argmax(1)==y).sum()))
        atomic_save(hit[new],OUT/f'actual{t:02}.pt')
        return result

    def evaluation_features(self,old_only=False):
        out=super().evaluation_features(old_only)
        if getattr(self,'record_eval',False) and not old_only:
            self.cached=out
        return out


def record(p,t,ref):
    s=p.s
    counts=s['scores'][t]
    assert set(counts)==set(COUNT)
    assert all(counts[k]==int(ref[t][k]) for k in ('samples','old_n','new_n'))
    groups=p.manifest['partitions']['train'][t-1]
    visits=[v for v in s['training_records'] if v['task']==t-1]
    steps=sum(v['steps'] for v in visits)
    assert len(visits)==50 and sum(v['visited'] for v in visits)==25*sum(map(len,groups))
    assert steps==25*sum(math.ceil(len(g)/16) for g in groups)==int(ref[t]['local_steps'])
    assert s['weight_steps'][t]['n']==steps and s['weight_steps'][t]['matrices']==24*steps
    assert s['merges']==list(range(t)) and s['history'].committed==set(range(t))
    assert all((t,r) in s['trajectory'] and path(t,r).is_file() for r in range(1,6))
    assert (OUT/f'factors_{t:02}.pt').is_file()
    row=dict(seed=0,track=ARM,stage=t,**counts,steps=steps,checks=1)
    emit(OUT/f'stage{t:02}.csv',[row])
    write(OUT,OUT/f'cost{t:02}.json',dict(communication=s['communication'],
        peak_bytes=torch.cuda.max_memory_allocated(),steps=s['weight_steps'][t]))
    log('verified',ARM,t,counts['hits'],counts['old_hits'],counts['new_hits'],steps,guard())


def main():
    ref=reference()
    assert joint.selftest()
    p=init(Trajectory,training=True)
    if p.s['phase'] in ('task_start','complete') and p.s['task']>1:
        record(p,p.s['task'],ref)
    while p.s['phase']!='complete':
        phase=p.s['phase']
        t=p.s['task']+1
        if phase in ('task_start','round_start','committed','ready_evaluation'):
            guard()
        if phase=='ready_evaluation':
            with observe(p.model):
                p.s['scores'][t]=p.score()
        p.step()
        if phase=='committed':
            p.restore()
            record(p,t,ref)
    assert len(p.s['trajectory'])==45 and set(p.s['scores'])==set(range(1,11))
    log('complete',ARM,guard())


if __name__=='__main__':
    main()
