"""One-round training-side diagnostic. The original test loaders are never called."""
import copy
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as fn

import centers
import joint
import solver

FIRST=Path(os.environ['FIRST']).resolve()
SECOND=Path(os.environ['SECOND']).resolve()
assert Path(solver.__file__).resolve().parent==FIRST
assert Path(joint.__file__).resolve().parent==SECOND
spec=importlib.util.spec_from_file_location('first_runner',FIRST/'worker.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
base,replay,prev,guard,log=old.base,old.replay,old.prev,old.guard,old.log
ROOT=old.ROOT
assert ROOT not in (FIRST,SECOND)
from research.stat_ablation.oat import lda
from reports.transport_width_20261206.replay import nested_basis,choose_weights

ARMS=('start','F','D','H','Z','L','S','W','R')
DERIVED=('H','Z','L','S','W')
HEADS=('frozen','rebuilt')


def readout(p,t,older,means,before,after):
    """Original LDA including the support scatter. Expose means and precision for the probe."""
    packets=replay.packed(p,before,after,t)
    state,centers_now=replay.advance(packets,before,after,older,means,20)
    precision,w,b=lda(centers_now,state['scatter'],state['counts'].sum())
    assert torch.isfinite(precision).all()
    assert int(state['counts'].sum()-older['counts'].sum())==sum(len(x) for x,_ in after)
    return (None,w.to(p.device),b.to(p.device)),centers_now.cpu().double(),precision.cpu().double()


def cpu_features(p,cache):
    return [(z.cpu(),y.cpu()) for z,y in (prev.embed(p,x) for x in cache)]


def cat_z(part):
    return torch.cat([z.double() for z,_ in part])


def probe(p,t,older,means,sample,query):
    _,mu,w=readout(p,t,older,means,sample,sample)
    pairs=[(z.double(),torch.zeros_like(z,dtype=torch.double)) for z,_ in sample]
    weights,band,eff=choose_weights(pairs,older)
    size=list(map(lambda s:len(s[0]),sample))
    a,rowsum=centers.response(cat_z(sample),torch.cat([y for _,y in sample]),
                                 means.double(),nested_basis()[:,:64],torch.cat(weights))
    assert (mu[:-20]-means).abs().max()<1.e-10
    current=(a[-20:]@cat_z(sample)-mu[-20:]).abs().max().item()
    assert current<1.e-6
    q=[(x.double(),y) for x,y in query]
    gs,vs,ids,meta=centers.gradients(q,mu,w)
    pull,trans=centers.pullbacks(gs,vs,a,size)
    compact=centers.compact_error(sample,means.double(),nested_basis()[:,:64],weights,vs,pull['H'])
    fd=centers.derivative_check(a,q,mu,w,gs,pull['H'],ids)
    meta.update(p_n=sum(size),band='equal' if np.isinf(band) else band,ess=eff,
                map_row_error=rowsum,translation_error=trans,difference_error=fd,
                current_error=current,compact_error=compact,classes=len(mu))
    return a,mu,gs,pull,meta


@torch.enable_grad()
def vjps(p,cols,cache,pre,pi,qi,gs,pull):
    """One source forward per batch. Accumulate feature vector products in each client."""
    mats={name:torch.as_tensor(m,device=p.device,dtype=torch.float32)
          for name,m in zip(p.model.adapters,cols,strict=True)}
    jobs=('Z','H','L','S','W')
    result={n:np.zeros((12,1536,64)) for n in jobs}
    discrepancy=0.
    used=0
    with old.passive_probe(p.model),old.zero_probe(p.model,mats) as tensors:
        params=[par for pair in tensors.values() for par in pair]
        for k,(batches,labels) in enumerate(cache):
            assert torch.equal(labels,pre[k][1])
            n=len(labels)
            target=torch.zeros((len(jobs),n,768),dtype=torch.double)
            target[0,qi[k]]=gs[k]
            for j,name in enumerate(jobs[1:],1):
                target[j,pi[k]]=pull[name][k]
            target=target.to(p.device,dtype=torch.float32)
            accum=torch.zeros((len(jobs),24,768,64),device=p.device)
            start=0
            for batch in batches:
                p.budget()
                end=start+len(batch)
                z=fn.normalize(p.model.backbone.forward_features(batch)[:,0],dim=1)
                discrepancy=max(discrepancy,float((z.detach().cpu()-pre[k][0][start:end]).abs().max()))
                assert discrepancy<1.e-5
                vectors=target[:,start:end]
                take=torch.nonzero(vectors.ne(0).any(dim=(1,2)),as_tuple=True)[0].tolist()
                for pos,j in enumerate(take):
                    values=torch.autograd.grad(z,params,grad_outputs=vectors[j],
                                               retain_graph=pos+1<len(take))
                    with torch.no_grad():
                        accum[j]+=torch.stack(values)
                    used+=1
                start=end
                del z
            assert start==n and torch.isfinite(accum).all()
            for name,buf in zip(jobs,accum.cpu().numpy(),strict=True):
                result[name]+=buf.reshape(12,1536,64)
    # Z carries only the queries. Each other buffer carries only its support term.
    for name in jobs[1:]:
        result[name]+=result['Z']
    return result,discrepancy,used


def angle(a,b):
    x,y=a.ravel(),b.ravel()
    assert min(np.linalg.norm(x),np.linalg.norm(y))>1.e-12
    return float((x@y)/(np.linalg.norm(x)*np.linalg.norm(y)))


def directions(p,seed,t,key,support,weights,history,fixed,cache,pre,pi,qi,gs,pull):
    prev_cells,_,_=base.rebuild(p,key,history,support,weights)
    assert not p.packets and p.s['history'].committed==set(range(t-1))
    fed=prev_cells['F_low'].reshape(12,1536,32)
    sp,err=old.pools(p,fed)
    aa=sp.basis.astype('f')
    cells={'start':(aa,np.zeros_like(fed,dtype='f')),'F':(aa,fed.astype('f'))}
    x,y,rivals,parts,_=old.probes_for(p,seed,t,cache,qi,pre,fixed)
    g,c=sp.objective(old.gradient(p,fixed,sp.cols,x,y,rivals['J'],parts['J']))
    bounds=[]
    def solve(name,mat):
        guard()
        fixed_basis=name=='R'
        anchored=name=='D'
        avg=None if anchored else np.ones(1)
        raw,info,_=joint.joint(sp,mat,anchored=anchored,fixed=fixed_basis,average=avg)
        a,b,deploy_err=sp.deploy(raw,fixed_basis)
        h,_=sp.metrics(a,b)
        value=solver.gains(mat,h)
        if anchored:
            value-=solver.gains(mat,sp.unit(sp.f))
        observed=min(value)
        assert abs(observed-info['lower'])<=1.e-5
        assert not anchored or observed>=-1.e-6
        assert observed<=info['upper']+1.e-5
        cells[name]=(a,b)
        for tag in ('dual_weights','step_weights'):
            info.pop(tag)
        bounds.append(dict(arm=name,deployed=observed,deploy_gap=info['upper']-observed,
                           matrix_error=deploy_err,**info))
        log('solved',key,name,info['iterations'],observed,info['upper'],guard())
    solve('D',g)
    del x,y,g
    coeff,probe_err,actions=vjps(p,sp.cols,cache,pre,pi,qi,gs,pull)
    meta=dict(pool_error=err,zero_error=probe_err,backward_batches=actions,
              cos_H_L=angle(coeff['H'],coeff['L']),cos_H_Z=angle(coeff['H'],coeff['Z']),
              cos_H_S=angle(coeff['H'],coeff['S']),cos_H_W=angle(coeff['H'],coeff['W']),
              remote_ratio=np.linalg.norm(coeff['H']-coeff['L'])/np.linalg.norm(coeff['H']),
              all_feedback_ratio=np.linalg.norm(coeff['H']-coeff['Z'])/np.linalg.norm(coeff['H']))
    for name in DERIVED+('R',):
        z,_=sp.objective(coeff['H' if name=='R' else name][:,None])
        solve(name,z)
    diag=[]
    for arm in ARMS:
        h,m=sp.metrics(*cells[arm])
        assert max(m['norm_ratio'],m['op_ratio'])<=1+1.e-5
        a,b=[v.astype(float) for v in cells[arm]]
        step=b@(a@sp.cols)
        pred={'gain_'+n:float(np.sum(step*coef)) for n,coef in coeff.items()}
        diag.append(dict(arm=arm,**m,**pred))
    return cells,diag,bounds,meta


def evaluate(head,features,geometry=None):
    metrics,flags=old.score(head,features,'v')
    if geometry is not None:
        mu,w=geometry
        values,hit=centers.operator(features[0].cpu().double(),features[1].cpu(),mu,w)
        assert np.array_equal(hit.numpy(),flags['hit'])
        metrics.update(values)
    return metrics,flags['hit']


def lock_and_score(p,t,older,means,cells,cache,pre,pi,qi,fixed,op,source_mu,meta):
    ps=prev.subset(pre,pi)
    results,heads,locks={},{},[]
    for arm in ARMS:
        guard()
        old.install(p,cells[arm])
        post=pre if arm=='start' else cpu_features(p,cache)
        now=ps if arm=='start' else prev.subset(post,pi)
        head,m,w=readout(p,t,older,means,ps,now)
        actual,cm,cw=readout(p,t,older,means,pre,post)
        center_err=(m-source_mu-op@(cat_z(now)-cat_z(ps))).abs().max().item()
        assert center_err<1.e-5,(arm,center_err)
        heads[arm]=(actual,cm,cw)
        parts=prev.subset(post,qi)
        for k,(z,y) in enumerate(parts):
            features=(z.to(p.device),y.to(p.device))
            results['q','frozen',arm,k]=evaluate(fixed,features)
            results['q','rebuilt',arm,k]=evaluate(head,features,(m,w))
        values=[results['q','rebuilt',arm,k][0] for k in range(10)]
        tally=sum(v['hits'] for v in values)
        if arm=='start':
            assert tally==meta['q_hits']
        locks.append(dict(arm=arm,center_error=center_err,q_hits=tally,
                          q_nearest_old=sum(v['nearest_old'] for v in values),
                          q_ties=sum(v['ties'] for v in values),
                          q_u=sum(v['utility']*v['n'] for v in values)/meta['q_n'],
                          test_loaded=p.accesses['test_loaded']))
    return heads,locks,results


def compare(key,results,fit,query,val):
    frozen={(r['arm'],r['head'],int(r['slot'])):r for r in old.read(SECOND/f'clients_{key}.csv')
            if r['arm'] in ('start','F','D')}
    rows=[]
    worst=0.
    for head in HEADS:
        for arm in ARMS:
            for k in range(10):
                row=dict(arm=arm,head=head,slot=k,fit=len(fit[k]))
                for group,part in (('q',query),('v',val)):
                    def cell(tag):
                        return results[group,head,tag,k]
                    stats=base.paired(cell(arm),cell('start'),cell('F'))
                    assert len(part[k])==stats['n']
                    assert stats['hits']==stats['within']-stats['stolen']
                    for field in ('n','hits','within','cross','stolen','margin','loss','kept',
                                  'start_gained','start_lost','fed_gained','fed_lost','utility',
                                  'nearest_old','ties','mean_distance'):
                        label=group+'_'+field
                        row[label]=stats.get(field)
                        if arm in ('start','F','D') and label in frozen[arm,head,k]:
                            r=frozen[arm,head,k][label]
                            if field in ('margin','loss'):
                                worst=max(worst,abs(float(r)-stats[field]))
                            else:
                                assert int(r)==stats[field],(key,arm,head,k,label,r,stats[field])
                rows.append(row)
    assert worst<1.e-7
    return rows,worst


def trial(p,seed,t,older,means,history,ref):
    assert not torch.is_grad_enabled() and not p.accesses['test_loaded']
    assert not any(b.count_nonzero() for b in p.model.b_parameters())
    key=f'{seed}_{t:02d}'
    def save(tag,rows):
        path=ROOT/f'{tag}_{key}.csv'
        table=[dict(seed=seed,stage=t,**row) for row in rows]
        if path.exists():
            assert old.read(path)==[{k:'' if v is None else str(v) for k,v in row.items()} for row in table]
        else:
            old.export(path,table)
    p.model.eval()
    support,fit,query,val,weights=replay.groups(p,seed,t)
    fixed=replay.readout(p,fit,older,means)
    cache=prev.prepare(p,support)
    pi,qi=prev.positions(support,fit,query)
    pre=cpu_features(p,cache)
    op,mu,gs,pull,meta=probe(p,t,older,means,prev.subset(pre,pi),prev.subset(pre,qi))
    cells,diag,bounds,info=directions(p,seed,t,key,support,weights,history,fixed,cache,pre,pi,qi,gs,pull)
    heads,locks,results=lock_and_score(p,t,older,means,cells,cache,pre,pi,qi,fixed,op,mu,meta)
    del cache
    assert not p.accesses['test_loaded']
    save('lock',locks)
    save('geometry',diag)
    save('bounds',bounds)
    log('locked',key,info['cos_H_L'],guard())
    valid=prev.prepare(p,val)
    for arm in ARMS:
        guard()
        old.install(p,cells[arm])
        head,cm,cw=heads[arm]
        for k,item in enumerate(valid):
            features=prev.embed(p,item)
            results['v','frozen',arm,k]=evaluate(fixed,features)
            results['v','rebuilt',arm,k]=evaluate(head,features,(cm,cw))
        log('held out',key,arm,*[sum(results['v',h,arm,k][0]['hits'] for k in range(10)) for h in HEADS])
    rows,worst=compare(key,results,fit,query,val)
    assert len(rows)==180 and not p.accesses['test_loaded']
    save('check',[dict(**ref,**meta,**info,ref_error=worst,train_steps=0,test_loaded=0,
                       peak_bytes=torch.cuda.max_memory_allocated())])
    save('clients',rows)
    log('point complete',key,len(rows),worst,guard())


@torch.no_grad()
def run(seed):
    """Original replay order with no test-image allowance, including at the final check."""
    done=ROOT/f'end_{seed}.csv'
    if done.exists():
        return
    p,prev_state,means=replay.load(seed)
    assert isinstance(p,base.ReadOnly)
    history=[base.previous.first(seed)]
    log('opening',seed,guard())
    for t in range(2,11):
        guard()
        p.collect_packets=t in replay.TARGETS and not (ROOT/f'clients_{seed}_{t:02d}.csv').exists()
        p.packets,p.ridge,p.tokens={},{},[]
        p.s.update(task=t-1,round=0,phase='task_start',stat_branches={'full':prev_state},unified_stats=prev_state)
        replay.reset(seed,t)
        p.initialize_task()
        path=replay.factor_path(2+seed,t)
        receipt=json.loads(path.with_name(f'stage{t:02d}.json').read_text())
        assert receipt['seed']==seed and receipt['task']==t and 'equal' in receipt
        payload=torch.load(path,map_location='cpu',weights_only=True)
        assert payload['task']==t and len(payload['layers'])==len(p.model.adapters)==12
        ref=replay.check_ref(p,payload)
        log('basis',seed,t,ref)
        if p.collect_packets:
            original=p.model
            p.model=copy.deepcopy(original)
            try:
                trial(p,seed,t,prev_state,means,history,ref)
            finally:
                p.model=original
        prev_state,means=replay.advance_archive(p,t,payload,prev_state,means)
        history.append(payload['layers'])
        assert not p.accesses['test_loaded']
        log('restored',seed,t)
    check=base.verify_end(p,prev_state,means,seed,0)
    old.export(done,[check])
    log('closed',check,guard())


if __name__=='__main__':
    assert __debug__ and tuple(replay.TARGETS)==(2,5,10)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7' and torch.cuda.device_count()==1
    assert 'PRO 5000' in torch.cuda.get_device_name(0)
    uuid=getattr(torch.cuda.get_device_properties(0),'uuid',None)
    if uuid is not None:
        assert str(uuid).lower().removeprefix('gpu-')==os.environ['DEVICE_UUID'].lower().removeprefix('gpu-')
    replay.Runner=base.ReadOnly
    locks=replay.exclusive()
    replay.setup()
    solver.checks()
    assert joint.selftest()
    log('checks',centers.selftest())
    for seed in (0,1):
        run(seed)
        torch.cuda.empty_cache()
    log('complete',guard())
