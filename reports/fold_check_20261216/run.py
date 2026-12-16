"""Single T1 forward pass. Stage-local fit rows are replaced by sufficient statistics."""
from pathlib import Path
import csv, os, time, gc
import numpy as np
import torch
import torch.nn.functional as F
import worker as replay
from limits import guard
from engine import contrast, state

def log(*args):
    print(round(time.time(),2),*args,flush=True)


def save(name,rows):
    f=Path(name)
    tmp=f.with_suffix('.partial')
    with tmp.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(f)


def split(ids,y,client,t):
    # -1 is reserved for the evaluator. Row ordering is original sample index order.
    side=np.full((4,len(y)),-1,dtype=np.int16)
    candidates=(np.arange(1024)[:,None] >> np.arange(10))&1
    supported=0
    decent=0
    for c in range(20*(t-1),20*t):
        ix=np.flatnonzero(y==c)
        ix=ix[np.argsort(ids[ix])]
        ix=np.random.default_rng(71000+c).permutation(ix)
        rows=ix[len(ix)//5 if t>1 else 0:]
        rows=rows[np.argsort(ids[rows])]
        a=np.bincount(client[rows],minlength=10)
        n=candidates@a
        sizes=np.minimum(n,len(rows)-n)
        j=int(sizes.argmax())
        if sizes[j]>=5:
            side[0,rows]=candidates[j,client[rows]]^(c%2)
            supported+=1
            decent+=len(rows)
        else:
            order=np.random.default_rng(72000+c).permutation(rows)
            side[0,order]=(np.arange(len(rows))>=len(rows)//2).astype(int)
        for r in range(1,4):
            side[r,rows]=np.random.default_rng(80000+1000*r+c).permutation(side[0,rows])
            assert sorted(side[r,ix])==sorted(side[0,ix])
        assert np.all(np.bincount(side[0,rows],minlength=2)>=5)
    assert ((side<0)==(side[0]<0)[None]).all()
    return side, supported, decent


@torch.no_grad()
def collect(p,t,seen,t1_state):
    ids=np.array([i for group in p.manifest['partitions']['train'][t-1] for i in group],dtype=int)
    clients=np.concatenate([np.full(len(group),j,dtype=int)
                            for j,group in enumerate(p.manifest['partitions']['train'][t-1])])
    assert len(set(ids))==len(ids) and not seen.intersection(ids)
    seen.update(ids)
    ys=np.asarray(p.manifest['labels']['train'])[ids]
    assert np.all(ys//20==t-1)
    side,n_ok,n_ok_rows=split(ids,ys,clients,t)
    net=p.model.backbone
    assert not net.training and not torch.is_grad_enabled()
    att={}
    def hook(i):
        def grab(module,inputs,out):
            att[i]=F.normalize(out[:,0].contiguous(),dim=-1)
        return grab
    handles=[net.blocks[i].attn.register_forward_hook(hook(i)) for i in (5,9)]
    batches=[]
    offset=0
    try:
        for xb,yb in p.loader(p.raw[0],ids.tolist(),p.cfg['batch']):
            att.clear()
            x=p.test_tf(xb.to(p.device))
            z=F.normalize(net.forward_features(x)[:,0],dim=1)
            assert set(att)=={5,9}
            batches.append(torch.cat([z,att[5]/np.sqrt(2.),att[9]/np.sqrt(2.)],dim=1))
            assert np.array_equal(yb.cpu().numpy(),ys[offset:offset+len(yb)])
            offset+=len(yb)
    finally:
        for h in handles:h.remove()
    assert offset==len(ys)
    x=torch.cat(batches).double()
    assert x.shape==(len(ids),2304) and torch.isfinite(x).all()
    err=float((x.norm(dim=-1)-np.sqrt(2.)).abs().max())
    assert err<1e-5
    y=F.one_hot(torch.as_tensor(ys,device=x.device),20*t).double()
    def stats(where):
        index=torch.tensor(np.flatnonzero(where),device=x.device)
        u,v=x[index],y[index]
        return ((u.T@u).cpu().numpy(),(u.T@v).cpu().numpy(),v.sum(0).cpu().numpy())
    packs=[[stats(row==f) for f in range(2)] for row in side]
    def delta(a,b):
        return max(float(np.max(np.abs(i-j))) for i,j in zip(a,b))
    def combine(a,b):
        return tuple(i+j for i,j in zip(a,b))
    all_fit=combine(*packs[0])
    gap=max(delta(combine(*f),all_fit) for f in packs)
    add_gap=0.
    mean_err=''
    if t==1:
        for f in range(2):
            sum_local=tuple(np.zeros_like(a) for a in packs[0][f])
            for k in range(10):
                if np.any((side[0]==f)&(clients==k)):
                    sum_local=combine(sum_local,stats((side[0]==f)&(clients==k)))
            add_gap=max(add_gap,delta(packs[0][f],sum_local))
        means=all_fit[1][:768].T/all_fit[2][:,None]
        mean_err=float(np.max(np.abs(means-t1_state['means'].detach().cpu().numpy())))
        assert mean_err<1e-4,mean_err
    assert max(add_gap,gap)<1.e-8
    # Verify directly on current-fit rows only, with fixed synthetic coefficients.
    h=contrast(20*t)
    probe=np.random.default_rng(44000+t).normal(size=(2304,4))*.03
    check=0.
    for f in (0,1):
        keep=side[0]==f
        xq=x[torch.as_tensor(keep,device=x.device)].cpu().numpy()
        yq=h[ys[keep],:4]
        er=yq-xq@probe
        g,b,n=packs[0][f]
        v=probe.T@(b@h[:,:4])
        via=h[:,:4].T@(n[:,None]*h[:,:4])-v-v.T+probe.T@g@probe
        check=max(check,float(np.max(abs(er.T@er-via))))
    assert check<1.e-7
    mask=side[0]<0
    n_train=int((~mask).sum())
    assert all(sum(s[2].sum() for s in r)==n_train for r in packs)
    audit=(x[torch.as_tensor(mask,device=x.device)].cpu().numpy(),ys[mask].copy())
    row=dict(seed=0,stage=t,loaded=len(ids),fit=n_train,held=int(mask.sum()),
             fold0=int((side[0]==0).sum()),fold1=int((side[0]==1).sum()),whole_classes=n_ok,
             whole_images=n_ok_rows,fallback_classes=20-n_ok,paired_fold_max_abs=gap,
             client_sum_max_abs=add_gap if t==1 else '',direct_error_max_abs=check,
             t1_mean_max_abs=mean_err,norm_error=err,test_access=p.accesses['test_loaded'],
             storage=guard(),cuda_allocated_high=int(torch.cuda.max_memory_allocated()))
    return packs,audit,row


@torch.no_grad()
def main():
    assert __debug__ and torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['CUDA_VISIBLE_DEVICES'][4:].lower()
    replay.setup()
    key=('ir','rrs',0,'equal')
    p,_,ref,_=replay.restore(key,replay.selected(key))
    p.model.requires_grad_(False)
    log('restored',p.cfg['seed'],p.cfg['alpha'],guard())
    seen=set()
    checks=[]
    stages=[]
    heldout=[]
    for t in range(1,11):
        guard()
        before=time.time()
        pack,ev,row=collect(p,t,seen,ref)
        checks.append(row)
        stages.append(pack)
        heldout.append(ev)
        save('CHECKS.csv',checks)
        log('features',t,'images',len(seen),'held',row['held'],'seconds',round(time.time()-before,2))
    assert sorted(seen)==list(range(24000))
    assert p.accesses['test_loaded']==0 and p.accesses['train_loaded']==24000
    del p,ref,pack,ev
    gc.collect()
    torch.cuda.empty_cache()
    log('forward complete',guard())
    for _ in range(450):
        if Path('stage.py').is_file():break
        guard()
        time.sleep(2)
    from stage import evaluate, train
    out=train(stages,checks,log,save,guard)
    log('all heads frozen',guard())
    evaluate(out,heldout,log,save)
    log('complete',guard())

if __name__=='__main__':
    main()
