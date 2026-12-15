"""Certificate for the intersection of physical and historical operator budgets.

Work in physical coordinates X, with sum ||X_l||_F^2 <= 1, rank <= r and
||X_l P_l||_2 <= 1 in every layer. P is symmetric in the full coordinate
frame. No accuracy, validation losses or testing data are used here.
"""
import numpy as np
from scipy.optimize import minimize
from solver import gains,singular,sqrt_pair,tr


def restrict(g,p,base=None):
    if base is None:
        return g,p
    assert np.max(abs(tr(base)@base-np.eye(base.shape[-1])))<1.e-8
    t=tr(base)@p
    # Right-multiplying by either t or sqrt(t t^T) gives the same nonzero singular values.
    return g@base[:,None],sqrt_pair(t@tr(t))[0]


class Intersect:
    def __init__(self,g,p,r,offset=None,average=None):
        l,k,m,q=g.shape
        assert p.shape==(l,q,q) and r<=q<=m
        self.L,self.K,self.Q,self.r=l,k,q,r
        self.p=p
        self.off=np.zeros(k) if offset is None else np.asarray(offset)
        self.g=g
        self.w=np.full(k,1./k) if average is None else np.asarray(average)
        assert abs(self.w.sum()-1)<1e-10 and min(self.w)>0
        self.mean=average is not None
        z=g.transpose(0,2,1,3).reshape(l,m,k*q)
        mat=tr(z)@z
        assert np.isfinite(mat).all()
        self.cross=np.ascontiguousarray(mat.reshape(l,k,q,k,q).transpose(0,1,2,4,3)).reshape(-1,k)
        self.eye=np.eye(q)
        sigma=singular(np.einsum('k,lkij->lij',self.w,g))
        self.scale=max(np.linalg.norm(sigma[:,:r])*.5,1.e-10)
        self.pre=sqrt_pair(np.eye(q)+tr(p)@p)[1]
        self.calls=0

    def objective(self,x,history=True):
        self.calls+=1
        k,q,l,r=self.K,self.Q,self.L,self.r
        lam=x[:k]
        eta=self.scale*x[k]
        basis=eta*self.eye[None]
        if history:
            # Full factor parametrization. Precondition both small and large eigenvalues of P.
            a=self.pre@x[k+1:].reshape(l,q,q)
            term=self.p@a
            basis=basis+self.scale*(term@tr(term))
            penalty=self.scale*np.sum(a*a)
        else:
            penalty=0.
        inv=np.linalg.inv(np.linalg.cholesky(basis))
        cross=(self.cross@lam).reshape(l,k,q,q)
        gram=np.einsum('lkij,k->lij',cross,lam)
        sym=inv@gram@tr(inv)
        val,vec=np.linalg.eigh(.5*(sym+tr(sym)))
        # Weighted best rank-r approximation, including the 1/2 from the quadratic penalty.
        v=tr(vec[:,:,-r:])@inv
        right=.5*tr(v)@v
        physical=right@gram@right
        client=np.einsum('lkij,lij->k',cross,right)-self.off
        grad_eta=1.-np.trace(physical,axis1=1,axis2=2).sum()
        grad_mu=(2*tr(self.pre)@(a-tr(self.p)@(physical@term))).ravel() if history else np.empty(0)
        value=eta+penalty+.25*val[:,-r:].sum()-lam@self.off
        gap=(val[:,-r]-(val[:,-r-1] if q>r else 0))/np.maximum(val[:,-1],1.e-30)
        self.cache=dict(right=right,client=client,gap=gap.min(),eta=eta,penalty=penalty,
                        bound=value,transform=inv,physical=physical)
        return value/self.scale,np.r_[client/self.scale,grad_eta,grad_mu]

    def actual(self,w):
        # Recompute the spectral term directly in FP64 instead of relying on a Gram eigensolve.
        m=np.einsum('k,lkij->lij',w[:self.K],self.g)
        a=self.cache['transform']
        u,s,v=np.linalg.svd(m@tr(a),full_matrices=False)
        step=.5*(u[:,:,:self.r]*s[:,None,:self.r])@(v[:,:self.r]@a)
        ub=.25*np.square(s[:,:self.r]).sum()+self.cache['eta']+self.cache['penalty']-w[:self.K]@self.off
        assert abs(self.cache['bound']-ub)<1.e-7*(1+abs(ub))
        return step,ub

    def correct(self,step,history):
        if not history:
            return step/max(np.linalg.norm(step),1.e-16)
        u,s,_=np.linalg.svd(step@self.p,full_matrices=False)
        # Per response mode, rescale only until it reaches the spectral budget.
        energy=tr(u)@step
        masses=(energy**2).sum(-1)
        limits=1./np.maximum(s,1.e-13)
        def total(t):
            return np.sum(masses*np.minimum(t,limits)**2)
        lo,hi=0.,1.
        while total(hi)<1. and hi<128.:
            hi*=2
        for _ in range(48):
            mid=(lo+hi)*.5
            if total(mid)>1.:
                hi=mid
            else:
                lo=mid
        return (u*np.minimum(lo,limits)[:,None,:])@energy

    def solve(self,history=True,maxiter=300):
        k,q,l=self.K,self.Q,self.L
        x=np.r_[self.w,1.]
        self.objective(x,False)
        norms=np.sqrt(np.maximum(np.linalg.eigvalsh(tr(self.p)@self.cache['physical']@self.p)[:,-1],0))
        if history and max(norms)>.5:
            x=np.r_[x,(np.broadcast_to(self.eye,(l,q,q))*.12).ravel()]
            active=True
        else:
            active=False
        def optimize(x,active):
            def normalized(u):
                z=u.copy()
                s=z[:k].sum()
                z[:k]/=s
                cost,jac=self.objective(z,active)
                jac[:k]=(jac[:k]-(jac[:k]@z[:k]))/s+2*(s-1.)
                return cost+(s-1.)**2,jac
            bounds=([(v,v) for v in self.w] if self.mean else [(1.e-11,None)]*k)
            bounds+=[(1.e-7,None)]+[(None,None)]*(len(x)-k-1)
            res=minimize(normalized,x,jac=True,bounds=bounds,method='L-BFGS-B',
                         options=dict(ftol=5.e-14,gtol=2.e-8,maxiter=maxiter,maxcor=10))
            x=res.x.copy()
            assert x[:k].sum()>0
            x[:k]=self.w if self.mean else x[:k]/x[:k].sum()
            self.objective(x,active)
            return res,x
        res,x=optimize(x,active)
        raw,upper=self.actual(x)
        raw_op=singular(raw@self.p)[:,0]
        if history and not active and max(raw_op)>1.:
            x=np.r_[x,(np.broadcast_to(self.eye,(l,q,q))*.12).ravel()]
            res,x=optimize(x,True)
            raw,upper=self.actual(x)
            raw_op=singular(raw@self.p)[:,0]
        norm=np.linalg.norm(raw)
        step=self.correct(raw,history)
        c=gains(self.g,step)-self.off
        lower=float(self.w@c if self.mean else min(c))
        assert lower<=upper+1.e-7 and np.linalg.norm(step)<=1+1.e-7
        assert not history or singular(step@self.p)[:,0].max()<=1+1.e-7
        assert np.min(x[:k+1])>=0 and abs(x[:k].sum()-1)<1.e-9
        records=[dict(layer=j,raw_op=float(op),raw_norm=norm) for j,op in enumerate(raw_op)]
        stats=dict(lower=lower,upper=upper,gap=upper-lower,eta=self.cache['eta'],
                   trace_z=self.cache['penalty'],iterations=res.nit,evals=self.calls,
                   optimizer_success=int(res.success),raw_op=max(raw_op),raw_norm=norm,
                   correction=np.linalg.norm(step-raw),eigengap=self.cache['gap'],
                   step_weights=x[:k],dual_weights=x[:k])
        return step,stats,records


def joint(space,g,anchored=True,fixed=False,history=True,average=None,**kwargs):
    # g is the spectral-budget gradient used in the preceding study.
    p=space.hs*space.size/space.b[:,None,None]
    f=space.f/space.size
    target=g@p[:,None]
    reference=gains(target,f)
    offset=reference if anchored else np.zeros_like(reference)
    basis=np.linalg.qr(tr(space.refc),mode='reduced')[0] if fixed else None
    local,metric=restrict(target,p,basis)
    solver=Intersect(local,metric,space.R,offset=offset,average=average)
    step,info,history_log=solver.solve(history=history,**kwargs)
    if fixed:
        step=step@tr(basis)
    achieved=gains(target,step)-offset
    assert np.allclose(np.min(achieved) if average is None else average@achieved,info['lower'],atol=1e-8)
    assert info['upper']>=(-1e-7 if anchored else np.min(reference)-1e-7)
    return step*space.size,info,history_log


def selftest():
    from solver import Space
    rng=np.random.default_rng(1501)
    l,k,m,q,r=3,5,11,7,3
    g=rng.normal(size=(l,k,m,q))/np.sqrt(m*q*l)
    p=rng.normal(size=(l,q,q))
    p=sqrt_pair(p@tr(p)+.01*np.eye(q))[0]
    s=Intersect(g,p,r)
    x=np.r_[s.w,1.]
    x=np.r_[x,rng.normal(size=l*q*q)*.14]
    _,jac=s.objective(x)
    delta=np.eye(len(x))*1.e-6
    fd=np.array([(s.objective(x+h)[0]-s.objective(x-h)[0])/2.e-6 for h in delta])
    assert max(abs(fd-jac))<1.e-6
    # A rank-one optimum with both budgets active.
    vec=np.array([1.,1.])[None,None,None,:]
    px=np.diag([2.,.5])[None]
    # Add a zero output to meet m >= q.
    case=np.concatenate([vec,vec*0],axis=2)
    for hist,truth in [(True,3/np.sqrt(5)),(False,np.sqrt(2))]:
        step,info,rec=Intersect(case,px,1).solve(history=hist)
        assert abs(info['upper']-truth)<1.e-6 and abs(step.sum()-truth)<1.e-5,(info,step)
    # No spectral constraint active. The exact Frobenius support is known.
    z=Intersect(g,.1*p,r,average=np.full(k,1./k))
    _,info,_=z.solve()
    assert abs(info['upper']-np.linalg.norm(singular(g.mean(1))[:,:r]))<1.e-6
    assert info['gap']<1.e-6
    h=p@p
    c=np.linalg.qr(rng.normal(size=(l,12,q)))[0]
    a=tr(c[:,:,:r])
    space=Space(a,c,h,rng.normal(size=(l,m,r)))
    normalized,_=space.objective(g)
    for old in (False,True):
        result,t,trace=joint(space,normalized,fixed=old)
        assert t['gap']<1.e-4,t
        assert t['lower']>=-1.e-6
        aa,bb,_=space.deploy(result,old)
        _,metrics=space.metrics(aa,bb)
        assert max(metrics['op_ratio'],metrics['norm_ratio'])<1+1.e-5
    return True


if __name__=='__main__':
    print(selftest())
