"""Six archived first rounds. Only auxiliary zero factors ever receive gradients."""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as fn
import probe as prev
from probe import base, replay, ROOT, guard, read, export, log
from research.aggregation_utility.pilot import passive_probe,zero_probe
from solver import Space,pool,gains,solve,checks

ARMS=('start','F','W','R0','J0','R','J','M','S','N','I','L','K')
HEADS=('frozen','rebuilt')
GROUPS=('q','v','old','new')
REF=Path(os.environ['REF_ROOT']).resolve()
assert REF!=ROOT and Path(prev.__file__).resolve().parent==Path(os.environ['LAST']).resolve()


def install(p,cell):
    a,b=cell
    for layer,m in zip(p.model.adapters.values(),a,strict=True):
        assert not layer.merged and m.dtype==np.float32
        layer.A.copy_(torch.from_numpy(m))
    prev.install(p,b.reshape(24,768,32))


def pools(p,fed):
    basis,cols,h,err=[],[],[],[]
    for name,m in p.model.adapters.items():
        a=m.A.detach().cpu().double().numpy()
        s=p.s['pending'][name].cpu().double().numpy()
        hist=p.s['history'].raw[name].cpu().double().numpy()
        c,metric,residual=pool(a,s,hist,float(p.ridge[name]))
        basis.append(a)
        cols.append(c)
        h.append(metric)
        err.append(residual)
    # FP32 rounding of the original rank-32 subspace is allowed.
    assert max(err)<1e-4,err
    return Space(np.stack(basis),np.stack(cols),np.stack(h),fed),max(err)


def probes_for(p,seed,t,cache,qi,pre,fixed):
    _,w,b=fixed
    z,y=[torch.cat(v).to(p.device) for v in zip(*prev.subset(pre,qi),strict=True)]
    x=torch.cat([torch.cat(batch)[ix.to(p.device)] for (batch,_),ix in zip(cache,qi,strict=True)])
    scores=fn.linear(z.double(),w,b)
    cut=20*(t-1)
    n=len(y)
    assert cut==len(w)-20 and len(x)==n and y.min()>=cut
    old=scores[:,:cut].argmax(1)
    scores.scatter_(1,y[:,None],-torch.inf)
    other=scores[:,cut:].argmax(1)+cut
    assert (other!=y).all()
    bounds=np.cumsum([len(q) for q in qi])[:-1]
    rng=np.random.default_rng(20261215+100*seed+t)
    ids=np.arange(n)
    shuffled=old[torch.as_tensor(rng.permutation(n),device=p.device)]
    random=rng.permutation(n)
    label=ids.copy()
    labels=y.cpu().numpy()
    for cls in np.unique(labels):
        block=np.where(labels==cls)[0]
        label[block]=rng.permutation(block)
    assert np.array_equal(labels,labels[label]) and torch.equal(old.sort()[0],shuffled.sort()[0])
    slots=np.repeat(np.arange(10),[len(q) for q in qi])
    meta=dict(n_q=n,swapped_old=int((old!=shuffled).sum()),
              moved_I=int((slots!=slots[random]).sum()),moved_L=int((slots!=slots[label]).sum()))
    rivals=dict(J=old,S=shuffled,N=other,I=old,L=old)
    partitions={name:np.split(order,bounds) for name,order in
                [('J',ids),('S',ids),('N',ids),('I',random),('L',label)]}
    assert all(np.array_equal(np.sort(np.concatenate(v)),ids) for v in partitions.values())
    return x,y,rivals,partitions,meta


@torch.enable_grad()
def gradient(p,fixed,cols,x,y,rival,groups):
    _,w,b=fixed
    mats={name:torch.as_tensor(m,dtype=torch.float32,device=p.device)
          for name,m in zip(p.model.adapters,cols,strict=True)}
    values=[]
    with passive_probe(p.model),zero_probe(p.model,mats) as probes:
        for ids in groups:
            for pair in probes.values():
                for par in pair:
                    par.grad=None
            for j in torch.as_tensor(ids,device=p.device).split(min(16,p.cfg['batch'])):
                p.budget()
                z=fn.normalize(p.model.backbone.forward_features(x[j])[:,0],dim=1)
                logits=fn.linear(z.double(),w,b)
                gap=logits.gather(1,y[j,None])-logits.gather(1,rival[j,None])
                assert torch.isfinite(gap).all()
                (gap.sum()/len(ids)).backward()
            values.append(np.stack([torch.cat([par.grad for par in pair]).detach().cpu().numpy()
                                     for pair in probes.values()]))
    grad=np.stack(values,axis=1).astype(float)
    assert grad.shape==(12,10,1536,64) and np.isfinite(grad).all()
    return grad


def construct(p,key,seed,t,history,support,weights,cache,qi,pre,fixed):
    prior,ck,local=base.rebuild(p,key,history,support,weights)
    assert not p.packets and p.s['history'].committed==set(range(t-1))
    fed=prior['F_low'].reshape(12,1536,32)
    sp,err=pools(p,fed)
    aa=sp.basis.astype('f')
    cells={name:(aa,prior[old].reshape(12,1536,32).astype('f'))
           for name,old in [('start','start'),('F','F_low'),('W','W_high')]}
    errors={name:0. for name in cells}
    x,y,rivals,parts,meta=probes_for(p,seed,t,cache,qi,pre,fixed)
    meta.update(pool_residual=err,ref_scale_error=ck['W_high']['ref_scale_error'],
                ls_error=ck['W_high']['least_squares_error'])
    g,c=sp.objective(gradient(p,fixed,sp.cols,x,y,rivals['J'],parts['J']))
    bounds,dual,diag,pred=[],[],[],[]
    def add(name,d,solo,fixed_basis=False,average=None):
        guard()
        z,info=solve(d,fixed=sp.fixed if fixed_basis else None,average=average)
        dw,sw=info.pop('dual_weights'),info.pop('step_weights')
        value=gains(d,z)
        assert np.isfinite(value).all() and abs(min(value)-info['lower'])<1e-7
        bounds.append(dict(arm=name,**info))
        for k in range(10):
            dual.append(dict(arm=name,slot=k,dual=dw[k],step=sw[k],
                             individual=solo[k],fraction=value[k]))
        raw=sp.from_unit(z)
        if name in ('R','J'):
            cells[name+'0'],errors[name+'0']=unpack(sp.deploy(raw,fixed_basis))
        matched=sp.match(raw)
        cells[name],errors[name]=unpack(sp.deploy(matched,fixed_basis))
        log('solve',key,name,info['lower'],info['upper'],info['evals'])
        return matched
    def unpack(out):
        a,b,e=out
        return (a,b),e
    add('R',g,c,True)
    j=add('J',g,c)
    add('M',g,c,average=weights)
    for name in ('S','N','I','L'):
        d,solo=sp.objective(gradient(p,fixed,sp.cols,x,y,rivals[name],parts[name]))
        add(name,d,solo)
        del d
    cells['K'],errors['K']=unpack(sp.deploy(sp.anchored(j)))
    assert set(cells)==set(ARMS)
    for arm in ARMS:
        u,m=sp.metrics(*cells[arm])
        if arm not in ('start','W','R0','J0'):
            assert abs(m['norm_ratio']-1)<1e-5,(arm,m)
        if arm in ('J0','R0','F'):
            assert abs(m['op_ratio']-1)<1e-5,(arm,m)
        rel=gains(g,u)
        if arm in ('J0','R0'):
            lower=next(row['lower'] for row in bounds if row['arm']==arm[0])
            assert abs(min(rel)-lower)<1e-5
        diag.append(dict(arm=arm,**m,deploy_error=errors[arm],worst_fraction=min(rel),
                         mean_fraction=np.mean(rel),**meta))
        pred.extend(dict(arm=arm,slot=k,n=len(qi[k]),individual=c[k],fraction=rel[k],
                         pred_margin=rel[k]*c[k]) for k in range(10))
    return cells,local,bounds,dual,diag,pred


def score(head,features,group):
    metrics,hit=prev.score(head,features,group)
    _,w,b=head
    z,y=features
    s=fn.linear(z.double(),w,b)
    cut=len(w)-20
    own,other=(s[:,:cut],s[:,cut:]) if group=='old' else (s[:,cut:],s[:,:cut])
    ix=y if group=='old' else y-cut
    margin=s.gather(1,y[:,None]).squeeze(1)-other.max(1).values
    within=own.argmax(1)==ix
    cross=s.argmax(1)<cut if group!='old' else s.argmax(1)>=cut
    metrics.update(margin=float(margin.mean()))
    flags=dict(hit=hit,inside=within.cpu().numpy(),old=cross.cpu().numpy() if group!='old' else (~cross).cpu().numpy(),
               pred=s.argmax(1).cpu().numpy(),y=y.cpu().numpy())
    return metrics,flags


def bind(p,t,older,means,fixed,cells,cache,pre,pi,qi):
    heads,audit,results,locks={},{},{},[]
    sub_pre=prev.subset(pre,pi)
    for a in ARMS:
        guard()
        install(p,cells[a])
        post=pre if a=='start' else [(z.cpu(),y.cpu()) for z,y in (prev.embed(p,u) for u in cache)]
        sub=sub_pre if a=='start' else prev.subset(post,pi)
        temp,dp=prev.head_from_pairs(p,t,older,means,sub_pre,sub)
        final,ds=prev.head_from_pairs(p,t,older,means,pre,post)
        heads[a]=dict(frozen=fixed,rebuilt=final)
        audit[a]=dict(fit_n=dp[0],fit_min=dp[1],fit_error=dp[2],fit_shift=dp[3],
                      support_n=ds[0],support_min=ds[1],support_error=ds[2],support_shift=ds[3])
        for k,(z,y) in enumerate(prev.subset(post,qi)):
            feat=z.to(p.device),y.to(p.device)
            results['rebuilt',a,'q',k]=score(temp,feat,'q')
            results['frozen',a,'q',k]=score(fixed,feat,'q')
        for h in HEADS:
            locks.append(dict(arm=a,head=h,q_n=sum(map(len,qi)),
                         q_hits=sum(results[h,a,'q',k][0]['hits'] for k in range(10)),read_test=0))
    return heads,audit,results,locks


def collect(key,results,local_flags,fit,query,weights):
    rows,flow=[],[]
    ref=base.prior_rows(key)
    for h in HEADS:
        for a in ARMS:
            for k in range(10):
                row=dict(head=h,arm=a,slot=k,fit=len(fit[k]),query=len(query[k]),weight=weights[k])
                for g in GROUPS:
                    def get(arm):
                        m,flags=results[h,arm,g,k]
                        return m,flags['hit']
                    value=base.paired(get(a),get('start'),get('F'))
                    row.update({g+'_'+name:v for name,v in value.items()})
                if h=='frozen':
                    flag=lambda u:results[h,u,'v',k][1]
                    data=base.previous.transitions(flag('start'),local_flags[k],flag('F'),flag(a))
                    if a=='F':
                        for col,v in data.items():
                            assert int(ref['fedavg',k][col])==v,(k,col,v,ref['fedavg',k][col])
                    flow.append(dict(arm=a,slot=k,n=row['v_n'],**data))
                rows.append(row)
    return rows,flow


def verify(key,rows):
    source={(r['head'],r['arm'],int(r['slot'])):r for r in read(REF/f'clients_{key}.csv')}
    worst=0.
    for row in rows:
        a=row['arm']
        if a not in ('start','F','W'):
            continue
        r=source[row['head'],a,row['slot']]
        assert row['fit']==int(r['fit']) and row['query']==int(r['query'])
        assert abs(row['weight']-float(r['weight']))<1e-12
        for g in GROUPS:
            for name in ('n','hits','within','cross','stolen','start_lost','start_gained',
                         'kept','fed_lost','fed_gained'):
                col=g+'_'+name
                assert row[col]==int(r[col]),(key,a,row['head'],row['slot'],col,row[col],r[col])
            worst=max(worst,abs(row[g+'_loss']-float(r[g+'_loss'])))
    assert worst<=1.e-7,worst
    return worst


def trial(p,seed,t,older,means,history,ref):
    assert not torch.is_grad_enabled()
    p.model.eval()
    assert all(not b.count_nonzero() for b in p.model.b_parameters())
    key=f'{seed}_{t:02d}'
    def write(tag,rows):
        table=[dict(seed=seed,stage=t,**row) for row in rows]
        path=ROOT/f'{tag}_{key}.csv'
        if path.exists():
            assert read(path)==[{k:'' if v is None else str(v) for k,v in r.items()} for r in table],tag
        else:
            export(path,table)
    before=p.accesses['test_loaded']
    support,fit,query,val,weights=replay.groups(p,seed,t)
    fixed=replay.readout(p,fit,older,means)
    cache=prev.prepare(p,support)
    pi,qi=prev.positions(support,fit,query)
    pre=[(z.cpu(),y.cpu()) for z,y in (prev.embed(p,u) for u in cache)]
    cells,local,bounds,dual,diag,pred=construct(p,key,seed,t,history,support,weights,cache,qi,pre,fixed)
    heads,audit,results,locks=bind(p,t,older,means,fixed,cells,cache,pre,pi,qi)
    del cache
    assert p.accesses['test_loaded']==before
    for tag,records in [('bounds',bounds),('dual',dual),('geometry',diag),('pred',pred),('lock',locks)]:
        write(tag,records)
    log('locked',key,guard())
    cache=base.data(p,t,support,val)
    assert p.accesses['test_loaded']-before==sum(base.SIZES[t])
    for a in ARMS:
        guard()
        install(p,cells[a])
        for (g,k),u in cache.items():
            features=prev.embed(p,u)
            for h in HEADS:
                results[h,a,g,k]=score(heads[a][h],features,g)
        counts=[sum(results[h,a,g,k][0]['hits'] for k in range(10)) for h in HEADS for g in ('v','old','new')]
        log('counts',key,a,*counts)
    local_flags=[]
    for k in range(10):
        install(p,(cells['F'][0],local[k]))
        local_flags.append(score(fixed,prev.embed(p,cache['v',k]),'v')[1])
    rows,flow=collect(key,results,local_flags,fit,query,weights)
    err=verify(key,rows)
    assert len(rows)==20*len(ARMS)
    write('flow',flow)
    write('check',[dict(arm=a,**ref,**audit[a],ref_loss_max_abs=err,train_steps=0,
                        old_test=base.SIZES[t][0],new_test=base.SIZES[t][1],
                        peak_bytes=torch.cuda.max_memory_allocated()) for a in ARMS])
    write('clients',rows)
    log('point complete',key,len(rows),err,guard())


if __name__=='__main__':
    assert __debug__ and tuple(replay.TARGETS)==(2,5,10)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7' and torch.cuda.device_count()==1
    assert 'PRO 5000' in torch.cuda.get_device_name(0)
    uuid=getattr(torch.cuda.get_device_properties(0),'uuid',None)
    if uuid is not None:
        assert str(uuid).lower().removeprefix('gpu-')==os.environ['DEVICE_UUID'].lower().removeprefix('gpu-')
    replay.Runner=base.ReadOnly
    base.trial=trial
    locks=replay.exclusive()
    replay.setup()
    checks()
    for seed in (0,1):
        base.run(seed)
        torch.cuda.empty_cache()
    log('complete',guard())
