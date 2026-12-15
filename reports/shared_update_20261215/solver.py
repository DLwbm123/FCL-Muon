"""Common signed updates. All fitting operates on projected training gradients."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

RANK=32
WIDTH=64


def tr(a):
    return a.swapaxes(-1,-2)


def sqrt_pair(h):
    w,v=np.linalg.eigh((h+tr(h))/2)
    if not np.all(w>0):
        raise ArithmeticError('history metric is not positive definite')
    return (v*np.sqrt(w)[...,None,:])@tr(v), (v/np.sqrt(w)[...,None,:])@tr(v)


def pool(a,s,h,jitter,width=WIDTH):
    """Orthonormal columns. The first r keep the old row space."""
    r,d=a.shape
    assert 0<r<width<d and jitter>0
    eye=np.eye(d)
    h=.5*(h+h.T)+jitter*eye
    z=eigh(.5*(s+s.T),h,subset_by_index=(d-width,d-1),check_finite=True)[1]
    init=a.T@sqrt_pair(a@a.T)[1]
    extra=z[:,:width-r].copy()
    extra-=init@(init.T@extra)
    extra-=init@(init.T@extra)
    u=np.linalg.qr(extra,mode='reduced')[0]
    c=np.column_stack((init,u))
    assert np.max(abs(c.T@c-np.eye(width)))<1e-9
    assert np.linalg.norm(a-(a@c)@c.T)<1e-8
    residual=np.linalg.norm(z-c@(c.T@z))/np.linalg.norm(z)
    return c,c.T@h@c,residual


def singular(a):
    z=tr(a)@a
    return np.sqrt(np.maximum(np.linalg.eigvalsh((z+tr(z))*.5)[...,::-1],0))


class Space:
    """Use L layers and one row stack of Q and V, never two independent input bases."""
    def __init__(self,basis,cols,h,fed):
        self.cols=cols
        self.basis=basis
        self.refc=basis@cols
        self.hs,self.hi=sqrt_pair(h)
        self.f=fed@self.refc
        self.hstep=self.f@self.hs
        self.b=singular(self.hstep)[:,0]
        assert np.min(self.b)>0
        self.fixed=np.linalg.qr(self.hs@tr(self.refc),mode='reduced')[0]
        self.size=np.linalg.norm(fed@basis)
        self.metric_size=np.linalg.norm(self.hstep)
        self.R=fed.shape[-1]

    def objective(self,grad):
        # grad: L x K x output x candidate
        k=(grad@self.hi[:,None])*self.b[:,None,None,None]
        individual=singular(k)[...,:self.R].sum(axis=(0,2))
        assert np.isfinite(individual).all() and np.min(individual)>1e-12
        return k/individual[None,:,None,None],individual

    def from_unit(self,y):
        return (y@self.hi)*self.b[:,None,None]

    def unit(self,x):
        return (x@self.hs)/self.b[:,None,None]

    def match(self,x):
        return x*(self.size/np.linalg.norm(x))

    def anchored(self,x):
        z=(.75*self.f+.25*x)@self.hs
        u,s,vt=np.linalg.svd(z,full_matrices=False)
        z=(u[:,:,:self.R]*s[:,None,:self.R])@vt[:,:self.R]
        return self.match(z@self.hi)

    def deploy(self,x,old=False):
        if old:
            # Basis is provided exactly as archived.
            a=self.basis.copy()
            b=x@np.linalg.pinv(self.refc)
        else:
            u,s,vt=np.linalg.svd(x,full_matrices=False)
            b=u[:,:,:self.R]*s[:,None,:self.R]
            a=vt[:,:self.R]@tr(self.cols)
        a=a.astype('f')
        b=b.astype('f')
        err=float(np.linalg.norm((b.astype(float)@(a.astype(float)@self.cols))-x)/max(np.linalg.norm(x),1e-16))
        assert err<1e-5,err
        return a,b,err

    def metrics(self,a,b):
        a,b=a.astype(float),b.astype(float)
        orth=np.max(abs(a@tr(a)-np.eye(self.R)))
        x=b@(a@self.cols)
        y=self.unit(x)
        proj=(a@tr(self.basis))
        cos=np.linalg.svd(proj,compute_uv=False)
        angles=np.arccos(cos.clip(0,1))*180/np.pi
        v=np.sqrt(np.maximum(1-(cos**2).sum(-1)/self.R,0))
        assert orth<=1e-5
        return y,dict(norm=np.linalg.norm(b@a),norm_ratio=np.linalg.norm(b@a)/self.size,
          op_ratio=singular(y)[:,0].max(),hist_fro_ratio=np.linalg.norm(x@self.hs)/self.metric_size,
          basis_sin_rms=v.mean(),mean_angle=angles.mean(),max_angle=angles.max(),orth_error=orth)


def gains(g,y):
    return np.einsum('lkij,lij->k',g,y)


def operator(g,lam,r):
    m=np.einsum('k,lkij->lij',lam,g)
    u,s,vt=np.linalg.svd(m,full_matrices=False)
    keep=(s[:,:r]>s[:,0,None]*1e-10)
    y=(u[:,:,:r]*keep[:,None,:])@vt[:,:r]
    gap=s[:,r-1]-(s[:,r] if s.shape[1]>r else 0.)
    return y,float(s[:,:r].sum()),float((gap/np.maximum(s[:,0],1e-30)).min())


def solve(g,r=RANK,fixed=None,average=None):
    """Return an implementable step and a certified bound, even with a dual tie."""
    raw=g
    if fixed is not None:
        g=g@fixed[:,None]
    l,k,m,q=g.shape
    start=np.ones(k)/k
    if average is not None:
        assert fixed is None and np.min(average)>0
        y,ub,gap=operator(g,average,r)
        return y,dict(upper=ub,lower=float(gains(g,y).min()),eigengap=gap,
                    solve_ok=1,evals=1,dual_weights=average,step_weights=average)
    # Pack all cross-products once. The largest subproblem is 640 by 640.
    z=g.transpose(0,2,1,3).reshape(l,m,k*q)
    mat=tr(z)@z
    assert np.isfinite(mat).all()
    cross=np.ascontiguousarray(mat.reshape(l,k,q,k,q).transpose(0,1,2,4,3)).reshape(-1,k)
    del mat,z
    records=[]
    def fg(w):
        # The optimizer may temporarily leave the simplex.
        t=(cross@w).reshape(l,k,q,q)
        h=np.einsum('lkij,k->lij',t,w)
        vals,vec=np.linalg.eigh((h+tr(h))*.5)
        s=np.sqrt(vals[:,::-1].clip(0))[:,:r]
        v=vec[:,:,::-1][:,:,:r]
        inv=np.divide(1.,s,out=np.zeros_like(s),where=s>np.maximum(1e-30,s[:,:1]*1e-8))
        grad=np.einsum('lkij,lij->k',t,(v*inv[:,None,:])@tr(v))
        if w.min()>=-1e-9 and abs(w.sum()-1)<1e-8:
            w=w.clip(0)
            records.append((float(s.sum()),float(grad.min()),w/w.sum()))
        return float(s.sum()),grad
    res=minimize(fg,start,jac=True,bounds=[(0.,1.)]*k,method='SLSQP',
                 constraints=[dict(type='eq',fun=lambda a:float(a.sum()-1),jac=lambda a:np.ones_like(a))],
                 options=dict(maxiter=160,ftol=1e-12))
    x=res.x.clip(0)
    assert x.sum()>0
    fg(x/x.sum())
    dual=min(records,key=lambda a:a[0])[2]
    best=max(records,key=lambda a:a[1])[2]
    y0,upper,gap=operator(g,dual,r)
    y1,_,_=operator(g,best,r)
    if gains(g,y1).min()>gains(g,y0).min():
        y,step=y1,best
    else:
        y,step=y0,dual
    if fixed is not None:
        y=y@tr(fixed)
    lower=float(gains(raw,y).min())
    assert lower<=upper+1e-7 and upper<=1+1e-6
    assert np.isfinite(y).all() and singular(y)[:,0].max()<=1+1e-7
    assert np.allclose(dual.sum(),1.) and dual.min()>=0
    return y,dict(upper=upper,lower=lower,eigengap=gap,solve_ok=int(res.success),
                  evals=len(records),dual_weights=dual,step_weights=step)


def checks():
    # Equal-spacing degeneracy has a strict gap between the mixed upper bound
    # and the best single rank-one update. Never report the bound as attained.
    phi=np.arange(3)*np.pi/3
    v=np.stack((np.cos(phi),np.sin(phi)),axis=-1)
    z=v[:,:,None]*v[:,None,:]
    y,r=solve(z[None],r=1)
    assert abs(r['upper']-.5)<1e-7 and r['lower']<=.25+1e-8
    # Same input covariance, opposite old rivals.
    for flag,goal in [(-1.,np.array([1.,0.])),(1.,np.array([0.,1.]))]:
        g=np.array([[1.,.5],[-flag,.5*flag]])[None,:,None,:]/np.sqrt(1.25)
        y,d=solve(g,r=1)
        assert np.allclose(y[0,0],goal) and d['upper']-d['lower']<1e-7
    rng=np.random.default_rng(720)
    h=rng.normal(size=(3,7,7))
    h=tr(h)@h+.1*np.eye(7)
    a=np.linalg.qr(rng.normal(size=(3,11,3)))[0].swapaxes(1,2)
    c=np.linalg.qr(np.concatenate((tr(a),rng.normal(size=(3,11,4))),axis=2))[0]
    b=rng.normal(size=(3,14,3))
    space=Space(a,c,h,b)
    g,_=space.objective(rng.normal(size=(3,6,14,7)))
    for f in [space.fixed,None]:
        y,info=solve(g,3,f)
        forms=g if f is None else g@f[:,None]
        w=info['dual_weights']
        mixed=np.einsum('k,lkij->lij',w,forms)
        gram=np.einsum('lij,lik->ljk',mixed,mixed)
        assert np.allclose(gram,tr(mixed)@mixed)
        predicted=np.sqrt(np.linalg.eigvalsh(gram)[:,-3:]).sum()
        assert abs(predicted-info['upper'])<1e-8
        assert info['upper']>=gains(g,y).min()-1e-7
        z=space.match(space.from_unit(y))
        aa,bb,_=space.deploy(z,f is not None)
        _,rec=space.metrics(aa,bb)
        assert abs(rec['norm_ratio']-1)<1e-5


if __name__=='__main__':
    checks()
    print('algebra checks passed')
