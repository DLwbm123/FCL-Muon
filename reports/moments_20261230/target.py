"""Estimate score drift from within-client, within-class variations.
Evaluate the reverse mapping under a historical second moment.
Only aggregate sufficient statistics are required by solve().
"""
import numpy as np
from contrast import fp32, logits, residual, solve as reverse


def sym(x):
    return (x+x.T)*.5


def packet(y,d):
    # Two triangular matrices and one full block in FP32.
    return tuple(fp32(v) for v in (y.T @ y,y.T @ d,d.T @ d))


def combine(parts):
    return tuple(sum(z) for z in zip(*parts,strict=True))


def local(y,d,label,rng,more):
    yy=residual(y,label)
    dd=residual(d,label)
    packets={'cell':packet(yy,dd)}
    if not more:
        return packets
    perm=np.arange(len(y))
    for k in np.unique(label):
        ids=rng.permutation(np.flatnonzero(label==k))
        perm[ids]=np.roll(ids,1)
    packets['shuffle']=packet(yy,dd[perm])
    packets['client']=packet(y-y.mean(0),d-d.mean(0))
    # For the class-only ablation, restore the cross-client mean term.
    # The control requests extra per-class counts and sums, kept out of cell.
    stats={}
    for k in np.unique(label):
        keep=label==k
        stats[int(k)]=(int(keep.sum()),fp32(y[keep].sum(0)),fp32(d[keep].sum(0)))
    return packets,stats


def add_between(cell,parts):
    # Law of total covariance for (pre,post-pre) inside each class.
    terms=[cell]
    cnum=0
    for k in sorted(set().union(*parts)):
        cnum+=1
        contrib=[v[k] for v in parts if k in v]
        if len(contrib)==1:
            continue
        n,y,d=map(np.asarray,zip(*contrib,strict=True))
        y_avg=y.sum(0)/n.sum()
        d_avg=d.sum(0)/n.sum()
        dy=(y/n[:,None]-y_avg)*np.sqrt(n[:,None])
        dd=(d/n[:,None]-d_avg)*np.sqrt(n[:,None])
        terms.append((dy.T @ dy,dy.T @ dd,dd.T @ dd))
    return combine(terms),cnum


def lift(n):
    # Orthonormal columns spanning the contrasts, orthogonal to 1.
    j=np.arange(1,n)
    i=np.arange(n)[:,None]
    q=np.where(i<j,1.,np.where(i==j,-j,0.))/np.sqrt(j*(j+1))
    assert np.max(np.abs(q.T @ q-np.eye(n-1)))<=2e-12
    return q


def psd(x,scale=0.):
    lam,vec=np.linalg.eigh(sym(x))
    s=max(np.max(np.abs(lam)),scale,1.e-14)
    assert lam.min()>=-1.e-4*s-1.e-10, (lam.min(),s)
    return sym((vec*np.maximum(lam,0.)) @ vec.T)


def forward(s,k,r):
    e,q=np.linalg.eigh(sym(s))
    assert e[-1]>0 and e[0]>-1e-5*e[-1]
    mask=e>e[-1]*1e-6
    a=(q[:,mask]/e[mask]) @ (q[:,mask].T @ k)
    # Truncated directions have zero slope for post minus pre.
    noise=psd(r-k.T @ a,np.linalg.norm(r,ord=2))
    return np.eye(len(s))+a,noise,int(mask.sum()),float(e[mask][0]/e[-1])


def inverse(t,noise,prior):
    cov=sym(t.T @ prior @ t+noise)
    # Regress pre minus post on post, with an identity-centred penalty.
    cross=t.T @ prior-cov
    lam=.1*np.trace(cov)/len(cov)
    assert lam>0
    gram=cov+np.eye(len(cov))*lam
    b=np.linalg.solve(gram,cross)
    err=np.linalg.norm(gram @ b-cross)/max(1.,np.linalg.norm(cross))
    assert err<=1.e-7
    return b,float(err)


def solve(packed,df,old,means,scatter,n,seed,extras):
    m=len(means)
    assert n>0 and df>0 and m>=2
    h=lift(m)
    s,k,r=(h.T @ u @ h/df for u in packed)
    t,noise,rank,ratio=forward(s,k,r)
    wc=h.T @ np.asarray(old[0],np.float64)
    within=psd(wc @ np.asarray(scatter,np.float64) @ wc.T/n)
    z=logits(old,means) @ h
    z-=z.mean(0)
    between=z.T @ z/m
    prior=sym(within+between)
    assert np.trace(prior)>0
    priors={'target':prior}
    if extras:
        ix=np.random.default_rng(seed).permutation(m)
        reorder=np.empty(m,dtype=int)
        reorder[ix]=np.roll(ix,1)
        assert np.all(reorder!=np.arange(m))
        p=h[reorder].T @ h
        priors.update(source=s,within=within,scaled=s*(np.trace(prior)/np.trace(s)),
                      perm=p.T @ prior @ p)
    models={}
    errs=[]
    for key,moment in priors.items():
        b,e=inverse(t,noise,moment)
        models[key]=fp32(h @ b @ h.T)
        errs.append(e)
    xx=s+k+k.T+r
    xd=-k-r
    # When the forward step is full-rank, the source mapping is just
    # the original inverse ridge, up to packet rounding.
    reproduced=inverse(t,noise,s)[0]
    direct=np.linalg.solve(sym(xx)+np.eye(m-1)*.1*np.trace(xx)/(m-1),xd)
    residual=float(np.linalg.norm(reproduced-direct)/max(1.,np.linalg.norm(direct)))
    if rank==m-1:
        assert residual<=1e-4
    return models,dict(rank=rank,df=df,dim=m-1,condition_ratio=ratio,
                       solve_error=max(errs),source_error=residual,
                       ratio_prior=float(np.trace(prior)/np.trace(s)),
                       between_share=float(np.trace(between)/np.trace(prior)),
                       noise_share=float(np.trace(noise)/max(1e-12,np.trace(r))))


def fit(pre,post,old,means,after,scatter,n,seed,extras=True):
    rng=np.random.default_rng(seed)
    parts=[]
    class_sums=[]
    samples=0
    cells=0
    for (z,label),(z1,l1) in zip(pre,post,strict=True):
        y=logits(old,z)
        d=logits(old,z1)-y
        labels=np.asarray(label)
        assert np.array_equal(labels,l1) and labels.min()>=len(means)
        cells+=len(np.unique(labels))
        samples+=len(labels)
        value=local(y,d,labels,rng,extras)
        if extras:
            value,stat=value
            class_sums.append(stat)
        parts.append(value)
    m=len(means)
    total=combine([p['cell'] for p in parts])
    models,info=solve(total,samples-cells,old,means,scatter,n,seed+9001,extras)
    info.update(samples=samples,cell_count=cells,clients=len(pre),
                formal_bytes=4*len(parts)*(m*(m+1)+m*m))
    if extras:
        merged,count=add_between(total,class_sums)
        assert count==20
        multiplicity=[sum(k in one for one in class_sums) for k in sorted(set().union(*class_sums))]
        info['shared_classes']=sum(z>1 for z in multiplicity)
        info['singleton_cells']=sum(int(v[0]==1) for q in class_sums for v in q.values())
        info['class_aux_bytes']=sum(len(q) for q in class_sums)*4*(1+2*m)
        for mode in ('client','class','shuffle'):
            data=merged if mode=='class' else combine([p[mode] for p in parts])
            group_count={'client':len(pre),'class':count,'shuffle':cells}[mode]
            mm,audit=solve(data,samples-group_count,old,means,scatter,n,seed+9001,False)
            models[mode]=mm['target']
            info[mode+'_rank']=audit['rank']
        # Exact control: class-only grouped reverse regression with the same
        # intercept and ridge as the original cell model.
        s,k,r=merged
        models['class_direct']=reverse(s+k+k.T+r,-k-r)[0]
    a0=logits(old,means).mean(0)
    a1=logits(old,after).mean(0)
    final={k:(b,fp32(a0-a1-a1 @ b)) for k,b in models.items()}
    return final,info
