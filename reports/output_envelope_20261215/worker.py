"""Run the third, independently frozen test. Reuse the first point and split routines."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import torch
import solver
import joint
import envelope

FIRST=Path(os.environ['FIRST']).resolve()
assert Path(solver.__file__).resolve().parent==FIRST
spec=importlib.util.spec_from_file_location('previous_point',FIRST/'worker.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
base,replay,guard,log=old.base,old.replay,old.guard,old.log
ROOT=old.ROOT
assert FIRST!=ROOT
SECOND=Path(os.environ['SECOND']).resolve()
assert SECOND!=ROOT and Path(joint.__file__).resolve().parent==SECOND
ARMS=('start','F','D','C','P','T','R','M','S','N','I','L','Fs','Ds','Dh')
SHAPE=('C','P','T','R','M','S','N','I','L')


def excess(x,f):
    """Largest eigenvalue of XX^T-FF^T via the thin joint QR; normalize per layer."""
    r=np.linalg.qr(np.concatenate([x,f],axis=2),mode='r')
    a,b=np.split(r,[x.shape[2]],axis=2)
    diff=a@solver.tr(a)-b@solver.tr(b)
    return np.maximum(0.,np.linalg.eigvalsh(.5*(diff+solver.tr(diff)))[:,-1])/solver.singular(f)[:,0]**2


def actual(cell,sp):
    a,b=[v.astype(float) for v in cell]
    weight=b@solver.sqrt_pair(a@solver.tr(a))[0]
    return weight,sp.unit(b@(a@sp.cols))


def construct(p,key,seed,t,history,support,weights,cache,qi,pre,fixed):
    prior,ck,local=base.rebuild(p,key,history,support,weights)
    assert not p.packets and p.s['history'].committed==set(range(t-1))
    fed=prior['F_low'].reshape(12,1536,32)
    sp,err=old.pools(p,fed)
    aa=sp.basis.astype('f')
    cells={'start':(aa,np.zeros_like(fed,dtype='f')),'F':(aa,fed.astype('f'))}
    x,y,rivals,parts,meta=old.probes_for(p,seed,t,cache,qi,pre,fixed)
    meta.update(pool_residual=err,ref_scale_error=ck['W_high']['ref_scale_error'],
                ls_error=ck['W_high']['least_squares_error'])
    g,c=sp.objective(old.gradient(p,fixed,sp.cols,x,y,rivals['J'],parts['J']))
    ref0,refh=actual(cells['F'],sp)
    rel=solver.singular(fed)
    ratios=rel[:,-1]/rel[:,0]
    assert min(ratios)>1.e-7
    # Repeat the prior intervention exactly. No label-based comparison enters C.
    ext,_,_=joint.joint(sp,g)
    da,db,de=sp.deploy(ext)
    if (solver.gains(g,actual((da,db),sp)[1])-solver.gains(g,refh)).min()< -1.e-6:
        da,db=cells['F']
        de=0.
    cells['D']=(da,db)
    errors={'start':0.,'F':0.,'D':de}
    frame=envelope.canonical(sp)
    bounds,dual,diag,pred,layers=[],[],[],[],[]
    def point(arm,z,individual):
        guard()
        offset=arm!='M'
        fix=arm=='R'
        avg=weights if not offset else None
        fr=envelope.canonical(sp,fixed=fix,total=arm=='T') if arm in ('R','T') else frame
        anchor,tmat,basis,rotation,right,left=fr
        # Full training derivatives are only required for the D reference and the local denominator.
        # The server-side objective below receives one 32 x 64 matrix per layer and client (32 x 32 in R).
        coeff=envelope.projected(z,fr)
        assert coeff.shape==(12,10,32,32 if fix else 64)
        ref=solver.gains(z,refh)
        off=ref if offset else np.zeros_like(ref)
        source=tmat if arm!='P' else np.ones_like(tmat)
        eq,info=envelope.solve(coeff,source,anchor,avg=avg,anchored=offset,total=arm=='T')
        step=basis@eq@solver.tr(rotation)*sp.size
        residual=max(np.max(abs(solver.gains(coeff,anchor)-ref)),
                     np.max(abs(solver.gains(coeff,eq)-solver.gains(z,sp.unit(step)))))
        assert residual<1.e-7,residual
        a,b,deploy=sp.deploy(step,fix)
        u,m=sp.metrics(a,b)
        value=solver.gains(z,u)
        score=value-off
        observed=float(min(score) if avg is None else avg@score)
        assert abs(observed-info['lower'])<=1.e-5,(arm,observed,info)
        fallback=int(offset and observed< -1.e-6)
        cells[arm]=cells['F'] if fallback else (a,b)
        errors[arm]=0. if fallback else deploy
        deployed=np.zeros_like(score) if fallback else score
        actual_value=float(min(deployed) if avg is None else avg@deployed)
        assert actual_value<=info['upper']+1.e-5
        dw,sw=info.pop('dual_weights'),info.pop('step_weights')
        bounds.append(dict(arm=arm,**info,fp32_lower=observed,fallback=fallback,
                     deployed_lower=actual_value,deploy_gap=info['upper']-actual_value,
                     projected_error=residual,coefficient_bytes=coeff.nbytes,
                     pre_norm=m['norm_ratio'],pre_op=m['op_ratio']))
        for k in range(10):
            dual.append(dict(arm=arm,slot=k,dual=dw[k],step=sw[k],individual=individual[k],
                             fed=ref[k],pre_value=value[k],objective=deployed[k]))
        log('solve',key,arm,info['iterations'],actual_value,info['upper'],fallback,guard())
    for name in ('C','P','T','R','M'):
        point(name,g,c)
    for name in ('S','N','I','L'):
        d,solo=sp.objective(old.gradient(p,fixed,sp.cols,x,y,rivals[name],parts[name]))
        point(name,d,solo)
        del d
    _,target=sp.metrics(*cells['C'])
    for name,ref,field in [('Fs','F','norm_ratio'),('Ds','D','norm_ratio'),('Dh','D','hist_fro_ratio')]:
        a,b=cells[ref]
        _,values=sp.metrics(a,b)
        assert min(values[field],target[field])>1.e-10
        mult=target[field]/values[field]
        cells[name]=(a,(mult*b.astype(float)).astype('f'))
        _,v=sp.metrics(*cells[name])
        errors[name]=abs(v[field]/target[field]-1)
        assert errors[name]<1.e-5
    assert set(cells)==set(ARMS)
    for arm in ARMS:
        u,m=sp.metrics(*cells[arm])
        phys,hist=actual(cells[arm],sp)
        pw,ph=excess(phys,ref0),excess(hist,refh)
        if arm in SHAPE:
            assert max(pw)<1.e-5
            if arm=='T':
                assert m['hist_fro_ratio']<=1+1.e-5
            elif arm!='P':
                assert max(ph)<1.e-5 and m['hist_fro_ratio']<=1+1.e-5
        rel=solver.gains(g,u)
        if arm in ('C','R','P','T'):
            assert (rel-solver.gains(g,refh)).min()>=-1.01e-6
        diag.append(dict(arm=arm,**m,deploy_error=errors[arm],
                         worst_fraction=min(rel),mean_fraction=np.mean(rel),**meta,
                         physical_excess=max(pw),history_excess=max(ph),min_factor_ratio=min(ratios)))
        pred.extend(dict(arm=arm,slot=k,n=len(qi[k]),individual=c[k],fraction=rel[k],
                         pred_margin=rel[k]*c[k]) for k in range(10))
        for j,sv in enumerate(solver.singular(u)):
            layers.append(dict(seed=seed,stage=t,arm=arm,layer=j,op_ratio=sv[0],
                        physical_excess=pw[j],history_excess=ph[j],factor_rank_ratio=ratios[j],
                        history_energy=np.sum(sv**2)*sp.b[j]**2,
                        physical_energy=np.linalg.norm(phys[j])**2))
    path=ROOT/f'layers_{key}.csv'
    if path.exists():
        assert old.read(path)==[{k:str(v) for k,v in r.items()} for r in layers]
    else:
        old.export(path,layers)
    return cells,local,bounds,dual,diag,pred


def verify(key,rows):
    refs={(r['head'],r['arm'],int(r['slot'])):r for r in old.read(SECOND/f'clients_{key}.csv')}
    worst=0.
    for row in rows:
        if row['arm'] not in ('start','F','D'):
            continue
        r=refs[row['head'],row['arm'],row['slot']]
        for k,v in row.items():
            if k in ('head','arm'):
                continue
            if k.endswith(('_R','_loss','_margin')) or k=='weight':
                worst=max(worst,abs(float(r[k])-v))
            else:
                assert int(r[k])==v,(key,k,r[k],v)
    assert worst<=1.e-7,worst
    return worst


if __name__=='__main__':
    assert __debug__ and tuple(replay.TARGETS)==(2,5,10)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7' and torch.cuda.device_count()==1
    assert 'PRO 5000' in torch.cuda.get_device_name(0)
    uuid=getattr(torch.cuda.get_device_properties(0),'uuid',None)
    if uuid is not None:
        assert str(uuid).lower().removeprefix('gpu-')==os.environ['DEVICE_UUID'].lower().removeprefix('gpu-')
    old.ARMS=ARMS
    old.construct=construct
    old.verify=verify
    replay.Runner=base.ReadOnly
    base.trial=old.trial
    locks=replay.exclusive()
    replay.setup()
    solver.checks()
    assert joint.selftest()
    envelope.selftest()
    for seed in (0,1):
        base.run(seed)
        torch.cuda.empty_cache()
    log('complete',guard())
