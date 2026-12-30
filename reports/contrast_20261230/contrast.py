"""Client-local class-conditioned transport of historical logit contrasts."""
import numpy as np


def fp32(a):
    return np.asarray(a,np.float32).astype(np.float64)


def centered(y):
    a=np.asarray(y,np.float64)
    return a-a.mean(1,keepdims=True)


def logits(head,x):
    w,b=head
    return centered(np.asarray(x,np.float64) @ w.T+b)


def packet(x,d):
    # The upload is the upper triangle of XX and the full XD, not cell means.
    return fp32(x.T @ x),fp32(x.T @ d)


def residual(x,ids):
    out=np.empty_like(x)
    for k in np.unique(ids):
        mask=ids==k
        out[mask]=x[mask]-x[mask].mean(0)
    return out


def local(x,y,ids,rng,controls):
    # x, y: same examples after and before adaptation in a common old head.
    d=y-x
    xc=residual(x,ids)
    dc=residual(d,ids)
    vals={'cell':packet(xc,dc)}
    if controls:
        rolled=np.empty_like(dc)
        for k in np.unique(ids):
            j=np.flatnonzero(ids==k)
            ix=rng.permutation(j)
            rolled[ix]=dc[np.roll(ix,1)]
        vals['shuffled']=packet(xc,rolled)
        vals['client']=packet(x-x.mean(0),d-d.mean(0))
        vals['raw']=packet(x,d)
    return dict(n=len(x),cells=len(np.unique(ids)),sums=vals,
                xsum=fp32(x.sum(0)),dsum=fp32(d.sum(0)))


def solve(xx,xd):
    n=len(xx)
    xx=(xx+xx.T)*.5
    rho=.1*np.trace(xx)/max(1,n-1)
    if rho<=1e-14:
        assert np.linalg.norm(xd)<=1e-7
        return np.zeros_like(xd),0.
    lhs=xx+np.eye(n)*rho
    ch=np.linalg.cholesky(lhs)
    b=fp32(np.linalg.solve(ch.T,np.linalg.solve(ch,xd)))
    err=float(np.linalg.norm(lhs @ b-xd)/max(1.,np.linalg.norm(xd)))
    assert err<=1e-4 and np.isfinite(b).all()
    return b,err


def fit(pre,post,old,mu0,mu1,seed,controls=True):
    # The historical head is shared. No current labels leave the client.
    nold=len(mu0)
    assert nold==len(mu1)==len(old[0])
    a0=logits(old,mu0).mean(0)
    a1=logits(old,mu1).mean(0)
    rng=np.random.default_rng(seed)
    parts=[]
    for (x,y),(z,labels) in zip(pre,post,strict=True):
        y,labels=np.asarray(y),np.asarray(labels)
        assert np.array_equal(y,labels) and np.all(y>=nold)
        parts.append(local(logits(old,z),logits(old,x),y,rng,controls))
    n=sum(v['n'] for v in parts)
    df=n-sum(v['cells'] for v in parts)
    assert n>df>0
    X=sum(v['xsum'] for v in parts)/n
    delta=sum(v['dsum'] for v in parts)/n
    zeros=np.zeros((nold,nold))
    def model(B,x0,x1):
        # A correction of the old centered scores. Its affine form can be folded.
        return B,fp32(x0-x1-x1 @ B)
    models={'identity':(zeros,np.zeros(nold)),'shift':model(zeros,a0,a1)}
    errors={}
    for variant in parts[0]['sums']:
        xx,xd=[sum(v['sums'][variant][k] for v in parts) for k in range(2)]
        if variant=='raw':
            xx=xx-n*np.outer(X,X)
            xd=xd-n*np.outer(X,delta)
        B,err=solve(xx,xd)
        errors[variant]=err
        models[variant]=model(B,a0,a1)
        if variant=='cell':
            models['newmean']=model(B,X+delta,X)
    width=nold
    size=len(parts)*4*((width*(width+1))//2+width**2)
    b,bias=models['cell']
    check=np.max(np.abs(a1+a1 @ b+bias-a0))
    assert check<=1e-4*max(1.,np.abs(a0).max())
    return models,dict(presamples=n,residual_df=df,clients=len(parts),width=nold,
                       formal_bytes=size,anchor_error=float(check),
                       normal_error=max(errors.values()),delta_norm=float(np.linalg.norm(b)),
                       anchor_shift=float(np.linalg.norm(a0-a1)),
                       current_bias=float(np.linalg.norm(delta-(a0-a1))))


def transform(old_scores,model):
    h=centered(old_scores)
    B,b=model
    return h+h @ B+b


def combine(native,conditional):
    # Keep both maxima and every new-class score. FP64 prevents a tied maximum
    # from flipping groups on subtraction. The archived predictions are FP32.
    cut=conditional.shape[1]
    assert len(native)==len(conditional) and native.shape[1]==cut+20
    v=np.asarray(native,np.float64).copy()
    x=v[:,:cut]
    x[:]=(conditional-conditional.max(1,keepdims=True))+x.max(1,keepdims=True)
    first=native.argmax(1)
    actual=v.argmax(1)
    expected=np.where(first<cut,conditional.argmax(1),first)
    assert np.isfinite(v).all() and np.array_equal(actual,expected)
    assert np.array_equal(x.max(1),native[:,:cut].max(1))
    return v
