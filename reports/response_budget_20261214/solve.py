"""Client-response least squares with one shared history constraint. No label inputs."""
import numpy as np

PRIMARY = ('F','W','M','C','H','D')
ARMS = ('start', *PRIMARY, 'Y','L','T')
SCALARS = ('M','C','H','Y','W')
HEADS = ('rebuilt','frozen')
GROUPS = ('q','v','old','new')


def transpose(x):
    return x.swapaxes(-1,-2)


def sym(x):
    return 0.5*(x+transpose(x))


def blocks(x,g):
    return np.sum((x@g)*x,axis=(-2,-1))


def energy(x,g):
    return float(blocks(x,g).sum())


def relative(x,y):
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1.e-30))


def spectral(c,h,z,limit):
    """Lagrange dual, in C-orthonormal coordinates. h and c are batched over blocks."""
    assert limit>0
    inv=np.linalg.inv(np.linalg.cholesky(c))
    mu,q=np.linalg.eigh(sym(inv@h@transpose(inv)))
    assert mu.min() >= -1.e-10*max(1.,float(mu.max()))
    mu=mu.clip(min=0.)
    v=transpose(inv)@q
    assert np.max(np.abs((transpose(v)@c@v)-np.eye(c.shape[-1])))<1.e-7
    zh=z@v
    mass=np.sum(zh**2,axis=1)
    def total(lam):
        return float(np.sum(mu*mass/(1+lam*mu)**2))
    if total(0.)<=limit:
        lam=0.
    else:
        lo,hi=0.,1.
        while total(hi)>limit:
            hi*=2.
            if not np.isfinite(hi):
                raise ArithmeticError('cannot bracket the history budget')
        for _ in range(80):
            mid=0.5*(lo+hi)
            if total(mid)>limit:
                lo=mid
            else:
                hi=mid
        lam=hi
        assert abs(total(lam)/limit-1)<1.e-9
    coeff=1./(1.+lam*mu)
    result=(zh*coeff[:,None,:])@transpose(v)
    direct=transpose(np.linalg.solve(c+lam*h,transpose(z)))
    gap=relative(result,direct)
    assert gap<=1.e-8
    assert relative(result@(c+lam*h),z)<=1.e-8
    return result,lam,gap,mu,mass,coeff


def form(inputs,weights,h,aat,prior):
    """Rebuild C, H and Z at the same local endpoints. Return installed FP32 values."""
    assert len(inputs)==len(h)==len(aat)==24 and len(weights)==10
    assert abs(sum(weights)-1.)<1.e-10 and min(weights)>0.
    assert max(np.max(abs(aat-np.eye(32))),0.)<1.e-5
    c,z,constant=[],[],[]
    for d,g,_ in inputs:
        assert d.shape==(10,768,32) and g.shape==(10,32,32)
        c.append(sym(np.einsum('i,ijk->jk',weights,g)))
        z.append(np.einsum('i,ijk->jk',weights,d@g))
        constant.append(weights @ blocks(d,g))
    c,z,constant=map(np.asarray,(c,z,constant))
    eig=np.linalg.eigvalsh(c)
    assert np.all(eig[:,0]>32*np.finfo(float).eps*eig[:,-1])
    f,w=prior['F_low'],prior['W_high']
    assert f.shape==w.shape==(24,768,32)
    ef,ew=energy(f,c),energy(w,c)
    hf,hw=energy(f,h),energy(w,h)
    nf,nw=energy(f,aat)**.5,energy(w,aat)**.5
    assert min(nf,nw,hf,hw,ef,ew)>0
    assert relative(w@c,z)<=1.e-5
    d,lam,gap,mu,mass,coeff=spectral(c,h,z,hf)
    def cast(x):
        return x.astype(np.float32).astype(np.float64)
    d=cast(d)
    factor=dict(W=1.,M=np.linalg.norm(f)/np.linalg.norm(w),C=(ef/ew)**.5,
                H=(hf/hw)**.5,Y=(energy(d,c)/ew)**.5)
    cells=dict(start=prior['start'],F=f,D=d,L=np.concatenate([w[:-2],f[-2:]]),
               T=np.concatenate([f[:-2],w[-2:]]))
    cells.update({a:cast(v*w) for a,v in factor.items()})
    assert set(cells)==set(ARMS)
    assert np.array_equal(cells['M'],prior['W_low'])
    err=relative(d@(c+lam*h),z)
    assert err<=1.e-5
    diagnostics,detail={},[]
    for a in ARMS:
        u=cells[a]
        assert np.isfinite(u).all() and np.array_equal(u,cast(u))
        ec,eh,step2=(blocks(u,g) for g in (c,h,aat))
        loss=constant-2*np.sum(u*z,axis=(1,2))+ec
        peak=np.linalg.svd(u,compute_uv=False)[:,0]
        assert np.min(loss)>=-1.e-9
        match={'M':step2.sum()**.5/nf,'C':ec.sum()/ef,'H':eh.sum()/hf,
               'D':eh.sum()/hf if lam>0 else 1.,'Y':ec.sum()/energy(d,c)}.get(a,1.)
        assert abs(match-1.)<=1.e-5
        diagnostics[a]=dict(scale=factor.get(a),multiplier=lam if a=='D' else None,
                ec=float(ec.sum()),eh=float(eh.sum()),norm_BA=float(step2.sum()**.5),
                norm_B=float(np.linalg.norm(u)),max_operator=float(peak.max()),
                norm_ratio=float(step2.sum()**.5/nf),current_ratio=float(ec.sum()/ef),
                history_ratio=float(eh.sum()/hf),loss=float(loss.sum()),
                match_error=abs(float(match)-1.),direct_error=gap,normal_error=err,
                min_eigen=float(eig[:,0].min()),max_condition=float((eig[:,-1]/eig[:,0]).max()))
        for i in range(24):
            detail.append(dict(arm=a,block=i,layer=i//2+1,part='QV'[i%2],
                       current=ec[i],history=eh[i],step2=step2[i],loss=loss[i],operator=peak[i]))
    val=lambda a,k:diagnostics[a][k]
    assert val('D','history_ratio')<=1+1.e-5
    assert val('D','loss')<=val('H','loss')*(1.+1.e-5)
    assert val('W','loss')<=val('D','loss')*(1.+1.e-5)
    assert np.isclose(val('L','loss')+val('T','loss'),val('W','loss')+val('F','loss'))
    for a in ARMS:
        diagnostics[a]['fit_reduction_pct']=100*(1-val(a,'loss')/val('F','loss'))
    modes=[dict(block=i,mode=j,h=mu[i,j],current_unconstrained=mass[i,j],factor=coeff[i,j])
           for i in range(24) for j in range(32)]
    return cells,diagnostics,detail,modes


def select(hits,diagnostics):
    return min(SCALARS,key=lambda a:(abs(hits[a]-hits['D']),diagnostics[a]['scale']))


def selfcheck():
    # Saturated and slack budgets on non-commuting matrices.
    g=np.random.default_rng(4819)
    c,h=(g.normal(size=(4,7,7)) for _ in range(2))
    c=c@transpose(c)+0.1*np.eye(7)
    h=h@transpose(h)+0.1*np.eye(7)
    w=g.normal(size=(4,11,7))
    z=w@c
    total=energy(w,h)
    for frac in (2.,.18):
        d,lam,*_=spectral(c,h,z,frac*total)
        if frac>1:
            assert lam==0 and relative(d,w)<1.e-10
        else:
            assert lam>0 and abs(energy(d,h)/total-frac)<1.e-8
            assert energy(d-w,c)<=energy((frac**.5-1)*w,c)
    # H proportional to C makes scalar shrinkage exact.
    u,lam,*_=spectral(c,3*c,z,.25*energy(w,3*c))
    assert abs(lam-1/3)<1.e-10 and relative(u,.5*w)<1.e-10
