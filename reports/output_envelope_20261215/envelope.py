"""Use the FedAvg output factor as the shared left frame.
Two simultaneous matrix inequalities reduce to a pair of rectangular spectral balls.
"""
import numpy as np
from scipy.optimize import minimize
from solver import gains,tr,sqrt_pair,singular


def simplex(h,b,w):
    """Minimize .5 w^T h w + b^T w over the simplex. Small active set with a fallback."""
    k=len(w)
    active=w>1.e-10
    for _ in range(2*k+2):
        ix=np.where(active)[0]
        n=len(ix)
        block=np.empty((n+1,n+1))
        block[:n,:n]=h[np.ix_(ix,ix)]
        block[:n,n]=block[n,:n]=1.
        block[n,n]=0.
        try:
            candidate=np.linalg.solve(block,np.r_[-b[ix],1.])[:n]
        except np.linalg.LinAlgError:
            break
        if min(candidate)<-1.e-10:
            active[ix[candidate.argmin()]]=False
            continue
        y=np.zeros(k)
        y[ix]=candidate.clip(0)
        y/=y.sum()
        grad=h@y+b
        if min(grad)>=grad@y-1.e-10:
            return y
        active[grad.argmin()]=True
    res=minimize(lambda z:(.5*(z@h@z)+z@b,h@z+b),w,method='SLSQP',jac=True,
        bounds=[(0.,1.)]*k,constraints=[dict(type='eq',fun=lambda z:z.sum()-1,jac=lambda z:np.ones(k))],
        options=dict(maxiter=70,ftol=1.e-12))
    z=res.x.clip(0)
    assert z.sum()>0
    return z/z.sum()


def svd(a):
    return np.linalg.svd(a,full_matrices=False)


def clip_ball(a):
    u,s,v=svd(a)
    return (u*np.minimum(s,1.)[:,None,:])@v


def op(a):
    return np.linalg.svd(a,compute_uv=False)[:,0]


def nuclear(a):
    return np.linalg.svd(a,compute_uv=False).sum()


def canonical(sp,fixed=False,total=False):
    """E0 E0^T = I, (T*E0)(T*E0)^T = I. Star denotes elementwise product."""
    r=sp.R
    p=sp.hs*(sp.size/sp.b)[:,None,None]
    if fixed:
        sub=np.linalg.qr(tr(sp.refc),mode='reduced')[0]
        projected=tr(sub)@p
        eig,v=np.linalg.eigh(projected@tr(projected))
        elem,rotation=np.sqrt(eig),sub@v
    else:
        elem,rotation=np.linalg.eigh((p+tr(p))*.5)
    assert elem.min()>0
    metric=sp.refc@tr(sp.refc)
    scale,inv=sqrt_pair(metric)
    anchor=inv@sp.refc@rotation
    h=(anchor*elem[:,None,:])@tr(anchor*elem[:,None,:])
    diagonal,u=np.linalg.eigh((h+tr(h))*.5)
    assert diagonal.min()>0
    b0=sp.f@np.linalg.pinv(sp.refc)@scale/sp.size
    if total:
        # In the physical left Gram's eigenbasis the total historical energy is separable.
        values,u=np.linalg.eigh(tr(b0)@b0)
        assert values.min()>0
    center=tr(u)@anchor
    left=scale@u
    # X = B_F left E rotation^T / B, Y = X P
    basis=b0@u
    t=elem[:,None,:]/np.sqrt(diagonal)[:,:,None]
    assert center.shape[-2]==r
    assert np.max(abs(center@tr(center)-np.eye(r)))<1.e-7
    if total:
        t=np.sqrt(values)[:,:,None]*elem[:,None,:]*sp.b[:,None,None]
        t=t*(np.sqrt(layersize(center))/np.linalg.norm(center*t))
    else:
        assert np.max(abs((t*center)@tr(t*center)-np.eye(r)))<1.e-7
    assert np.linalg.norm(basis@center@tr(rotation)-sp.f/sp.size)<1.e-8
    return center,t,basis,rotation,p@rotation,left


def layersize(m):
    return m.shape[0]*m.shape[1]


def projected(g,frame):
    anchor,t,basis,rotation,right,left=frame
    return tr(basis)[:,None]@g@right[:,None]


def solve(a,t,anchor,avg=None,anchored=True,iterations=320,tol=2.e-5,total=False):
    """Consensus ADMM. Any nonnegative unit-sum weights and any dual split give an upper bound."""
    layers,k,r,q=a.shape
    assert t.shape==anchor.shape==(layers,r,q) and t.min()>0
    offset=gains(a,anchor) if anchored else np.zeros(k)
    w=np.full(k,1./k) if avg is None else np.asarray(avg)
    qinv=1./(1+t*t)
    flat=a.transpose(1,0,2,3).reshape(k,-1)
    quad=(flat*qinv.ravel())@flat.T
    quad=(quad+quad.T)*.5
    rho=2*np.sqrt(w@quad@w/(r*layers))
    assert rho>1.e-14
    quad=quad/rho
    z,h=anchor.copy(),t*anchor
    d,e=np.zeros_like(t),np.zeros_like(t)
    upper=np.inf
    start=gains(a,anchor)-offset
    score=lambda v:min(v) if avg is None else w@v
    lower=float(score(start))
    best=anchor.copy()
    selected=w.copy()
    relax=1.55
    radius=np.sqrt(layersize(anchor))
    for step in range(1,iterations+1):
        center=(z-d+t*(h-e))*qinv
        if avg is None:
            w=simplex(quad,gains(a,center)-offset,w)
        m=np.einsum('k,lkij->lij',w,a)
        x=center+(m/rho)*qinv
        u=relax*x+(1.-relax)*z
        v=relax*(x*t)+(1.-relax)*h
        z=clip_ball(u+d)
        if total:
            h=(v+e)/max(1.,np.linalg.norm(v+e)/radius)
        else:
            h=clip_ball(v+e)
        d=d+u-z
        e=e+v-h
        if step<3 or step%8==0 or step==iterations:
            if total:
                trial=x/np.maximum(1.,op(x))[:,None,None]
                trial=trial/max(1.,np.linalg.norm(trial*t)/radius)
            else:
                trial=x/np.maximum(1.,np.maximum(op(x),op(x*t)))[:,None,None]
            value=score(gains(a,trial)-offset)
            if value>lower:
                lower=float(value)
                best=trial.copy()
                selected=w.copy()
            # No assumption of numerical convergence in these certificates.
            split=e*rho
            dual_h=radius*np.linalg.norm(split) if total else nuclear(split)
            bound=nuclear(m-t*split)+dual_h-w@offset
            if bound<upper:
                upper=float(bound)
                dual=w.copy()
            assert upper>=lower-1.e-7,(upper,lower)
            if upper-lower<=tol:
                break
    assert max(op(best))<1+1e-7
    assert (np.linalg.norm(t*best)/radius if total else max(op(t*best)))<1+1e-7
    assert np.all(dual>=0) and abs(dual.sum()-1)<1e-8
    return best,dict(lower=lower,upper=upper,gap=upper-lower,iterations=step,penalty=rho,
                     primal_residual=max(np.linalg.norm(x-z),np.linalg.norm(x*t-h)),
                     step_weights=selected,dual_weights=dual)


def direction(space,g,frame=None,history=True,fixed=False,total=False,**kw):
    if frame is None:
        frame=canonical(space,fixed,total)
    anchor,t,basis,rotation,_,left=frame
    coeff=projected(g,frame)
    assert np.max(abs(gains(coeff,anchor)-gains(g,space.unit(space.f))))<1.e-7
    y,info=solve(coeff,t if history else np.ones_like(t),anchor,total=total,**kw)
    x=basis@y@tr(rotation)*space.size
    assert np.max(abs(gains(coeff,y)-gains(g,space.unit(x))))<1.e-7
    info.update(weight_envelope=max(op(y)),
                history_envelope=max(op(t*y)) if not total else np.linalg.norm(t*y)/np.sqrt(layersize(y)),
                change=np.linalg.norm(x-space.f)/space.size)
    return x,info


def selftest():
    # A two-dimensional linear objective with the exact optimum 3/sqrt(5).
    v=np.ones((1,1,1,2))
    anchor=np.array([[[-1.,2.]]])/np.sqrt(5)
    t=np.array([[[2.,.5]]])
    x,info=solve(v,t,anchor,anchored=False,iterations=800,tol=1.e-9)
    assert abs(x.sum()-3./np.sqrt(5))<1.e-7 and info['gap']<1.e-7
    # With identical metrics, the two balls coincide and the support is the nuclear norm.
    rng=np.random.default_rng(33)
    shape=(3,7,5,11)
    a=rng.normal(size=shape)/30.
    center=tr(np.linalg.qr(rng.normal(size=(3,11,5)))[0])
    m=a.mean(1)
    y,d=solve(a,np.ones_like(center),center,avg=np.ones(7)/7,anchored=False,iterations=1000,tol=1.e-7)
    assert d['lower']>nuclear(m)-1.e-6
    # The canonical reduction preserves both matrix inequalities and the objective.
    from solver import Space
    c=np.linalg.qr(rng.normal(size=(3,18,11)))[0]
    b=rng.normal(size=(3,35,5))
    h=rng.normal(size=(3,11,11))
    p=Space(tr(c[:,:,:5]),c,h@tr(h)+.05*np.eye(11),b)
    g,_=p.objective(rng.normal(size=(3,7,35,11)))
    y,diag=direction(p,g,iterations=600)
    for z,f in [(y,p.f),(p.unit(y),p.unit(p.f))]:
        assert np.linalg.eigvalsh(z@tr(z)-f@tr(f)).max()<1.e-7
    assert diag['gap']<1.e-3
    for fixed,total in [(True,False),(False,True)]:
        yy,chk=direction(p,g,fixed=fixed,total=total,iterations=600)
        assert np.linalg.norm(yy@p.hs)<=np.linalg.norm(p.f@p.hs)+1e-6
        assert np.linalg.eigvalsh(yy@tr(yy)-p.f@tr(p.f)).max()<1.e-7
        if fixed:
            assert np.linalg.norm(yy[:,:,5:])<1.e-7
        assert chk['gap']<1.e-3
    return diag['gap']


if __name__=='__main__':
    print(selftest())
