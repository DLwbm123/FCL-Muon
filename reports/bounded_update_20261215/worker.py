"""Run the second, independently frozen test. Reuse the first point and split routines."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import torch
import solver
import joint

FIRST=Path(os.environ['FIRST']).resolve()
assert Path(solver.__file__).resolve().parent==FIRST
spec=importlib.util.spec_from_file_location('previous_point',FIRST/'worker.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
base,replay,guard,log=old.base,old.replay,old.guard,old.log
ROOT=old.ROOT
assert FIRST!=ROOT
ARMS=('start','F','J','D','B','R','U','M','S','N','I','L')
NEW=ARMS[3:]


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
    j,_=solver.solve(g)
    ja,jb,je=sp.deploy(sp.match(sp.from_unit(j)))
    cells['J']=(ja,jb)
    errors=dict(start=0.,F=0.,J=je)
    bounds,dual,diag,pred,layers=[],[],[],[],[]
    def point(arm,z,individual):
        guard()
        offset=arm not in ('B','M')
        fixed_basis=arm=='R'
        average=weights if arm=='M' else None
        step,info,trace=joint.joint(sp,z,anchored=offset,fixed=fixed_basis,
                                  history=arm!='U',average=average)
        a,b,err=sp.deploy(step,fixed_basis)
        u,metrics=sp.metrics(a,b)
        ref=solver.gains(z,sp.unit(sp.f))
        value=solver.gains(z,u)
        score=value-ref if offset else value
        observed=float(min(score) if average is None else average@score)
        assert abs(observed-info['lower'])<=1.e-5,(arm,observed,info)
        fallback=int(offset and observed< -1.e-6)
        cells[arm]=cells['F'] if fallback else (a,b)
        errors[arm]=0. if fallback else err
        dw,sw=info.pop('dual_weights'),info.pop('step_weights')
        deployed=np.zeros_like(score) if fallback else score
        actual=float(min(deployed) if average is None else average@deployed)
        assert actual<=info['upper']+1.e-5
        bounds.append(dict(arm=arm,**info,fp32_lower=observed,fallback=fallback,
                           deployed_lower=actual,deploy_gap=info['upper']-actual,
                           pre_norm=metrics['norm_ratio'],pre_op=metrics['op_ratio']))
        for k in range(10):
            dual.append(dict(arm=arm,slot=k,dual=dw[k],step=sw[k],individual=individual[k],
                             fed=ref[k],pre_value=value[k],objective=deployed[k]))
        log('solve',key,arm,info['iterations'],actual,info['upper'],fallback,guard())
    for name in ('D','B','R','U','M'):
        point(name,g,c)
    for name in ('S','N','I','L'):
        d,solo=sp.objective(old.gradient(p,fixed,sp.cols,x,y,rivals[name],parts[name]))
        point(name,d,solo)
        del d
    assert set(cells)==set(ARMS)
    for arm in ARMS:
        u,m=sp.metrics(*cells[arm])
        if arm!='start':
            assert m['norm_ratio']<=1+1e-5
        if arm in NEW and arm!='U':
            assert m['op_ratio']<=1+1e-5,(key,arm,m['op_ratio'])
        rel=solver.gains(g,u)
        if arm in ('D','R','U'):
            assert (rel-solver.gains(g,sp.unit(sp.f))).min()>=-1.01e-6
        diag.append(dict(arm=arm,**m,deploy_error=errors[arm],
                         worst_fraction=min(rel),mean_fraction=np.mean(rel),**meta))
        pred.extend(dict(arm=arm,slot=k,n=len(qi[k]),individual=c[k],fraction=rel[k],
                    pred_margin=rel[k]*c[k]) for k in range(10))
        for j,sv in enumerate(solver.singular(u)):
            layers.append(dict(seed=seed,stage=t,arm=arm,layer=j,op_ratio=sv[0],
                               rank32_last=sv[31],near_cap=int((sv>1-1.e-4).sum()),
                               history_energy=np.sum(sv**2)*sp.b[j]**2,
                               physical_energy=np.linalg.norm(cells[arm][1][j].astype(float)@
                                                cells[arm][0][j].astype(float))**2))
    path=ROOT/f'layers_{key}.csv'
    if path.exists():
        assert old.read(path)==[{k:str(v) for k,v in r.items()} for r in layers]
    else:
        old.export(path,layers)
    return cells,local,bounds,dual,diag,pred


def verify(key,rows):
    refs={(r['head'],r['arm'],int(r['slot'])):r for r in old.read(FIRST/f'clients_{key}.csv')}
    worst=0.
    for row in rows:
        if row['arm'] not in ('start','F','J'):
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
    for seed in (0,1):
        base.run(seed)
        torch.cuda.empty_cache()
    log('complete',guard())
