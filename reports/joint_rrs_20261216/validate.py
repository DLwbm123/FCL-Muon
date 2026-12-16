"""CPU-only algebra checks independent of any data or test labels."""
import numpy as np
from solver import Domain, criterion, packet, signed_qr, terms, select


def check():
    rg = np.random.default_rng(601216)
    r = 8
    m = 2*r
    h = rg.normal(size=(m,m))
    h = h.T@h + np.eye(m)
    eps = 1.e-4
    l = np.linalg.cholesky(h+eps*np.eye(m))
    lam = np.linspace(3.,.2,m)
    w,_ = signed_qr(rg.normal(size=(m,m)))
    z = np.linalg.solve(l.T,w)
    s = (l@w*lam) @ (l@w).T
    a = signed_qr(z[:,:r])[0].T.astype(np.float32).astype(float)
    u,_ = signed_qr(np.column_stack([a.T,z[:,r:]]))
    c = rg.normal(size=(4,m,m))
    c = c.swapaxes(1,2) @ c + np.eye(m)
    t = rg.normal(size=(4,2,40,m))
    p = np.array([.1,.2,.3,.4])
    k,active,_ = packet(c,t)
    domain = Domain(u.T@z,lam,u.T@h@u)
    direction = rg.normal(size=(r,r))*domain.live
    direction /= np.linalg.norm(direction)
    err = []
    for pooled in (True,False):
        params = terms(c,k,active,p,pooled)
        v,b = domain.frame(domain.zero)
        _,grad = criterion(v,params,True)
        g = domain.pullback(v,b,grad)
        f = lambda x: criterion(domain.frame(x*direction)[0],params)
        numerical = (f(1.e-5)-f(-1.e-5))/2.e-5
        err.append(abs(numerical-np.sum(g*direction)))
    assert max(err)<1.e-6,err
    bases,rows = select(a,u,z,lam,s,h,eps,c,t,p,55)
    assert rows[0]['client_drop']>0 and rows[1]['pooled_drop']>0
    assert np.array_equal(bases['J'].astype(np.float32),bases['J'])
    assert np.allclose(domain.project(np.ones_like(domain.zero))[:,-1],0.)
    assert np.linalg.norm(bases['G']-a)>0
    # Test the zero reference and tied cutoff cases independently.
    _,empty = select(a,u,z,lam,s,h,eps,c,t*0,p,55)
    assert empty[0]['choice']=='no_step'
    tied = Domain(u.T@z,lam*0+1,u.T@h@u)
    assert not np.any(tied.live)
    print('finite difference',max(err),'synthetic decreases',rows[0]['client_drop'],rows[1]['pooled_drop'])


if __name__=='__main__':
    check()
