"""Low-rank affine histories, client sufficient statistics, and pooled moment checks."""
import numpy as np


def sym(x):
    return (x+x.T)*.5


def wire(x):
    return np.asarray(x,np.float32).astype(np.float64)


def solve(g,k):
    reg=.1*np.trace(g)/len(g)+1e-6
    assert reg>0 and np.isfinite(reg)
    return np.linalg.solve(g+reg*np.eye(len(g)),k.T).T,reg


def affine(z, r, pair):
    u,b=pair
    return z+(z@r)@u.T+b


def compose(first, second, r):
    # Apply first, then second. A common right space makes composition exact.
    u,b=first
    v,c=second
    return u+v+v@(r.T@u), b+c+v@(r.T@b)


def reduced(mat, bias, r):
    delta=mat-np.eye(len(mat))
    u=delta@r
    assert np.max(np.abs(delta-u@r.T))<1e-9
    return u,bias


def packet(before, after, r):
    # Columns of the communicated moments are projected source coordinates.
    h=before@r
    d=after-before
    a,b=h.mean(0),d.mean(0)
    hc,dc=h-a,d-b
    return len(h),wire(a),wire(b),wire(hc.T@hc),wire(dc.T@hc)


def pool(packets):
    n=sum(m[0] for m in packets)
    a=sum(m[0]*m[1] for m in packets)/n
    b=sum(m[0]*m[2] for m in packets)/n
    g=sum(p+s*np.outer(x-a,x-a) for s,x,y,p,q in packets)/n
    k=sum(q+s*np.outer(y-b,x-a) for s,x,y,p,q in packets)/n
    return a,b,sym(g),k


def direct(stats, prior, mode):
    a,b,g,k=stats
    u0,b0=prior
    if mode=='Direct':
        u,_=solve(g,k)
    elif mode=='Cross':
        change,_=solve(g,k-u0@g)
        u=u0+change
    elif mode=='Offset':
        u=u0
    else:
        raise ValueError(mode)
    # An unpenalized intercept absorbs the old offset exactly.
    return u,b-u@a


def sandwich(scatter,u,r):
    left=scatter+u@(r.T@scatter)
    return sym(left+(left@r)@u.T)


def local_within(x, y, labels, r):
    d=y-x
    h=x@r
    values={}
    for cl in np.unique(labels):
        take=labels==cl
        values[int(cl)]=(int(take.sum()),wire(h[take].sum(0)),wire(d[take].sum(0)))
    return len(h),wire(h.T@h),wire(d.T@h),wire(d.T@d),values


def within(packets):
    n=sum(x[0] for x in packets)
    g=sum(x[1] for x in packets)
    k=sum(x[2] for x in packets)
    f=sum(x[3] for x in packets)
    sums={}
    for *_,cells in packets:
        for label,(count,x,d) in cells.items():
            m,a,b=sums.get(label,(0,0.,0.))
            sums[label]=(count+m,x+a,d+b)
    assert sum(v[0] for v in sums.values())==n
    for count,x,d in sums.values():
        g-=np.outer(x,x)/count
        k-=np.outer(d,x)/count
        f-=np.outer(d,d)/count
    g,k,f=sym(g)/n,k/n,sym(f)/n
    u,reg=solve(g,k)
    cov=sym(f-u@k.T-k@u.T+(u@g)@u.T)
    ev,b=np.linalg.eigh(cov)
    # Roundoff of FP32 moments can create tiny negative eigenvalues.
    assert ev[0]>=-max(1e-10,1e-4*ev[-1])
    if ev[0]<0:
        cov=sym((b*ev.clip(min=0))@b.T)
    return u,cov,dict(reg=reg,min_eval=float(ev[0]),clipped=float(-ev[ev<0].sum()))


def diagnostic(pre,post,labels,r,u,cov):
    # Independent within-class audit. Never used in the deployed prediction.
    x,y=pre.copy(),post.copy()
    for c in np.unique(labels):
        mask=labels==c
        x[mask]-=x[mask].mean(0)
        y[mask]-=y[mask].mean(0)
    fit=x+(x@r)@u.T
    err=y-fit
    n=len(x)
    truth=y.T@y/n
    cross=fit.T@err/n
    residual=err.T@err/n
    simple=fit.T@fit/n+cov
    scale=max(1e-12,np.linalg.norm(truth))
    raw_error=np.linalg.norm(cov-residual)/scale
    assert raw_error<=1e-5
    assert np.linalg.norm(truth-simple-cross-cross.T)/scale<1e-5
    return dict(current_trace=float(np.trace(truth)),noise_trace=float(np.trace(cov)),
                signed_cross=float(2*np.trace(cross)),unchecked_error=float(np.linalg.norm(simple-truth)/scale),
                ignored_cross=float(np.linalg.norm(cross+cross.T)/scale),
                residual_error=float(raw_error))


def budget(n,centers):
    val=float(np.sum(n*(1.-(centers*centers).sum(1))))
    assert 0<val<=float(n.sum())
    return val


def project(scatter, trace):
    factor=trace/float(np.trace(scatter))
    result=scatter*factor
    assert factor>0 and abs(np.trace(result)-trace)<1e-8*trace
    return result,factor


CENTERS=('Chain','Cross','Direct','Offset')
# Tuple entries select center estimator and the historical scatter recurrence.
ARMS={
    'Base':('Chain','Full'),
    'Cross':('Cross','Full'),
    'Direct':('Direct','Full'),
    'Offset':('Offset','Full'),
    'Within':('Chain','Within'),
    'Residual':('Chain','Residual'),
    'BaseTrace':('Chain','BaseTrace'),
    'WithinTrace':('Chain','WithinTrace'),
    'Budget':('Chain','Budget'),
    'CrossResidual':('Cross','Residual'),
    'CrossBudget':('Cross','CrossBudget'),
}


class History:
    def __init__(self,r):
        self.r=r
        self.birth=[]
        self.tracks={k:[] for k in CENTERS}
        self.scatter={}
        d,q=r.shape
        assert np.max(np.abs(r.T@r-np.eye(q)))<1e-10
        self.eye=(np.zeros((d,q)),np.zeros(d))

    def recover(self,initial,name):
        assert len(initial)==len(self.tracks[name])
        return np.vstack([affine(x,self.r,tr) for x,tr in zip(initial,self.tracks[name],strict=True)])

    def update(self,mu,n,old_scatter,full_scatter,step,pre,post,yy,older):
        r=self.r
        d,q=r.shape
        t=len(self.birth)+1
        width=len(mu)//t
        cut=(t-1)*width
        assert len(mu)==width*t==len(n)
        self.birth.append(mu[cut:].copy())
        if t==1:
            for name in CENTERS:
                self.tracks[name].append(self.eye)
            self.scatter={v:full_scatter for _,v in ARMS.values()}
            return {k:mu for k in CENTERS},dict()
        assert len(older)==t-2 and len(pre)==len(post)==len(yy)
        early,b,full,_=step
        base=reduced(early,b,r)
        stats=[]
        for period in older:
            packets=[packet(x,y,r) for x,y in zip(period,post,strict=True)]
            stats.append(pool(packets))
        means={}
        for name in CENTERS:
            for j,prev in enumerate(self.tracks[name]):
                target=compose(prev,base,r)
                if name!='Chain' and j<t-2:
                    target=direct(stats[j],target,name)
                self.tracks[name][j]=target
            self.tracks[name].append(self.eye)
            means[name]=self.recover(self.birth,name)
            assert np.array_equal(means[name][cut:],mu[cut:])
        error=float(np.abs(means['Chain']-mu).max())
        assert error<1e-8
        means['Chain']=mu
        assert np.array_equal(self.scatter['Full'],old_scatter)
        fed=[local_within(x,y,l,r) for x,y,l in zip(pre,post,yy,strict=True)]
        u,cov,extra=within(fed)
        audit=diagnostic(np.vstack(pre),np.vstack(post),np.concatenate(yy),r,u,cov)
        old_count=n[:cut]
        m=float(old_count.sum())
        step_full=reduced(full,np.zeros(d),r)[0]
        proxy=sandwich(old_scatter,step_full,r)
        fresh=sym(full_scatter-proxy)
        trace=budget(old_count,mu[:cut])
        joint=budget(old_count,means['Cross'][:cut])
        implied=budget(n[cut:],mu[cut:])
        assert abs(np.trace(fresh)-implied)/implied<1e-4
        scale={}
        trace_gaps={}
        for k,prev in self.scatter.items():
            if k=='Full':
                scale[k]=1.
                trace_gaps[k]=float(np.trace(proxy)/trace-1.)
                self.scatter[k]=full_scatter
                continue
            ls=step_full if k=='BaseTrace' else u
            tmp=sandwich(prev,ls,r)
            if k in ('Residual','Budget','CrossBudget'):
                tmp=tmp+m*cov
            target=joint if k=='CrossBudget' else trace
            trace_gaps[k]=float(np.trace(tmp)/target-1.)
            if k in ('BaseTrace','WithinTrace','Budget','CrossBudget'):
                tmp,scale[k]=project(tmp,target)
            else:
                scale[k]=1.
            self.scatter[k]=sym(tmp+fresh)
        extra.update(audit)
        occ=sum(len(m[-1]) for m in fed)
        per=8+4*(q+d+q*(q+1)//2+d*q)
        # Formal sizes only. No downlink, no networking overhead.
        wc=len(fed)*4*(q*(q+1)//2+d*q+d*(d+1)//2)+occ*(8+4*(d+q))
        extra.update(chain_error=error,scales=scale,trace_gaps=trace_gaps,
                     past_pairs=len(older),extra_passes=len(older)*sum(map(len,pre)),
                     cross_bytes=len(older)*len(fed)*per,within_bytes=wc,
                     prior_trace=trace,cross_trace=joint,count=m)
        return means,extra
