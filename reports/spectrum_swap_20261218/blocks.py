"""Physical Q/V spectra. A remains exactly the receiver's FP32 input factor."""
import os
from pathlib import Path
import math
import torch

ARMS=('adamw','equal')


def source(seed,arm,t):
    if arm=='adamw' and seed<2:
        folder=Path(os.environ[f'BASE{seed}'])/'src/runs/rrs_shared'
    else:
        folder=Path(os.environ['PATH'+str(2+seed if arm=='equal' else 6)])
    return folder/f'factors_{t:02}.pt'


def load(seed,arm,t):
    d=torch.load(source(seed,arm,t),map_location='cpu',weights_only=True)
    assert d['task']==t and len(d['layers'])==12 and set(map(int,d['layers']))==set(range(12))
    return d


def rel(x,y):
    return float((x-y).norm()/y.norm())


def effective(s):
    w=(s/s.norm()).square()
    return float(torch.exp(-torch.special.xlogy(w,w).sum()))


def decompose(a,b):
    assert a.shape==(32,768) and b.shape==(768,32) and a.dtype==b.dtype==torch.float32
    q,r=torch.linalg.qr(a.double().T,mode='reduced')
    assert torch.linalg.cond(r)<1.01
    x=b.double()@r.T
    u,s,v=torch.linalg.svd(x,full_matrices=False)
    gap=float((s[:-1]-s[1:]).min()/s[0])
    assert torch.isfinite(s).all() and s[0]>0 and s[-1]>1e-8*s[0] and gap>1e-10, (s,gap)
    err=rel((u*s)@v,x)
    assert err<1e-9
    return q,r,x,u,s,v,gap,err


def transform(a,b,ad,bd,stage):
    q,r,x,u,s,v,gap,err=decompose(a,b)
    qd,_,_,_,sd,_,_,_=decompose(ad,bd)
    n,nd=s.norm(),sd.norm()
    projection=math.sqrt(2.)*float((q-qd@(qd.T@q)).norm()/q.norm())
    if stage==2:
        assert torch.equal(a,ad) or projection<1e-5,projection
    h,hd=s/n,sd/nd
    record=dict(norm=float(n),donor_norm=float(nd),effective_rank=effective(s),
                donor_rank=effective(sd),smax=float(s[0]),smin=float(s[-1]),
                gap=gap,spectrum_distance=float((h-hd).norm()),basis_equal=int(torch.equal(a,ad)),
                basis_max_abs=float((a-ad).abs().max()),projector_relative=projection,
                reconstruction_relative=err,fp32_matrix_relative=0.,fp32_spectrum_relative=0.,
                fp32_norm_relative=0.,near_check_relative=0.)
    output={'native':b}
    targets={'shape':n*hd,'norm':nd*h}
    if stage==2:
        targets['both']=sd
    if gap<1e-5:
        vl,ss,ut=torch.linalg.svd((b.double()@a.double()).T,full_matrices=False)
        assert rel(ss[:32],s)<1e-9
    for mode,target in targets.items():
        ideal=(u*target)@v
        new=torch.linalg.solve_triangular(r,ideal.T,upper=True).T.float().contiguous()
        compact=new.double()@r.T
        sv=torch.linalg.svdvals(compact)
        checks={'fp32_matrix_relative':rel(compact,ideal),
                'fp32_spectrum_relative':rel(sv,target),
                'fp32_norm_relative':float(abs(sv.norm()/target.norm()-1))}
        if gap<1e-5:
            alt=(ut[:32].T*target)@vl[:,:32].T
            checks['near_check_relative']=rel(alt,ideal@q.T)
        for k,xerr in checks.items():
            assert xerr<1e-5,(k,xerr)
            record[k]=max(record[k],xerr)
        output[mode]=new
    return output,record


def candidates(seed,arm,t):
    own=load(seed,arm,t)
    donor=load(seed,ARMS[1-ARMS.index(arm)],t)
    choices={}
    records=[]
    for i,(a,bq,bv) in own['layers'].items():
        ad,bqd,bvd=donor['layers'][i]
        for label,b,bd in [('q',bq,bqd),('v',bv,bvd)]:
            params,details=transform(a,b,ad,bd,t)
            for mode,value in params.items():
                choices.setdefault(mode,{})[i,label]=value
            records.append(dict(seed=seed,arm=arm,stage=t,layer=i,block=label,**details))
    assert len(records)==24
    return own,choices,records
