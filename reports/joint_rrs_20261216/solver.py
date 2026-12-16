"""Secondary objective over a graph of admissible generalized RRS directions."""
import math
import numpy as np


def sym(x):
    return .5*(x+x.swapaxes(-2,-1))


def signed_qr(x):
    q,r = np.linalg.qr(x,mode='reduced')
    signs = np.where(np.diag(r)<0,-1.,1.)
    return q*signs,r*signs[:,None]


def smallest(s,h):
    t = np.linalg.cholesky(sym(h))
    y = np.linalg.solve(t,sym(s))
    return float(np.linalg.eigvalsh(sym(np.linalg.solve(t,y.T)))[0])


def aligned(x,a):
    # x has orthonormal columns. Return rows nearest to the original gauge.
    u,_,v = np.linalg.svd(a @ x,full_matrices=False)
    return ((u @ v) @ x.T).astype(np.float32).astype(float)


def gauge(a,candidate,seed):
    rng = np.random.default_rng(seed)
    r = len(a)
    if np.array_equal(a,candidate):
        return a.copy()
    pairs = rng.permutation(r).reshape(-1,2)
    directions = rng.choice([-1,1],size=len(pairs))
    c = 1.-np.linalg.norm(candidate-a)**2/(2.*np.sum(a*a))
    s = math.sqrt(max(1.-c*c,0.))
    x = a.copy()
    for (i,j),sign in zip(pairs,directions,strict=True):
        x[i] = c*a[i]-sign*s*a[j]
        x[j] = sign*s*a[i]+c*a[j]
    return x.astype(np.float32).astype(float)


def packet(c,t):
    # c: client x width x width. t: client x 2 x output x width.
    n,_,m = c.shape
    norm = np.linalg.norm(t,axis=(-2,-1))
    active = norm>0
    normalized = t/np.where(active,norm,1.)[:,:,None,None]
    product = normalized @ c[:,None]
    x = sym(product.swapaxes(-2,-1) @ product)
    i,j = np.triu_indices(m)
    # This is the K message payload; C is already available to the server.
    wire = x[...,i,j].astype('<f4').tobytes(order='C')
    decoded = np.zeros_like(x)
    decoded[...,i,j] = np.frombuffer(wire,dtype='<f4').reshape(n,2,-1)
    decoded[...,j,i] = decoded[...,i,j]
    eig,q = np.linalg.eigh(decoded)
    relative = eig[...,0]/np.maximum(eig[...,-1],1.e-300)
    if float(relative.min()) < -1.e-5:
        raise ArithmeticError('large negative packet eigenvalue')
    k = (q*eig.clip(min=0.)[...,None,:]) @ q.swapaxes(-2,-1)
    stats = dict(k_bytes=len(wire),negative_eigs=int((eig<0).sum()),min_eig_ratio=float(relative.min()),
                 zero_targets=int((~active).sum()))
    return sym(k),active,stats


def terms(c,k,active,p,pooled):
    weights = active*p[:,None]/2.
    C = np.einsum('ki,kab->ab',weights,c)
    if pooled:
        # Sum before taking the square root. Keep Q and V separate.
        w = weights.sum(axis=0)
        K = np.einsum('ki,kiab->iab',weights,k)/np.where(w>0,w,1.)[:,None,None]
    else:
        w = weights.ravel()
        K = k.reshape(-1,*c.shape[-2:])
    return C,K[w>0],w[w>0]


def criterion(v,params,gradient=False):
    c,k,w = params
    r = v.shape[1]
    cv = c @ v
    linear = np.sum(v*cv)/r
    if not len(w):
        return (0.,np.zeros_like(v)) if gradient else 0.
    kv = k @ v
    tiny = sym(v.T @ kv)
    if not gradient:
        ev = np.linalg.eigvalsh(tiny).clip(min=0)
        return float(linear-2.*(w @ np.sqrt(ev).sum(1))/np.sqrt(r))
    ev,z = np.linalg.eigh(tiny)
    ev = ev.clip(min=0)
    obj = float(linear-2.*(w @ np.sqrt(ev).sum(1))/np.sqrt(r))
    floor = np.maximum(ev[:,-1:]*1.e-12,1.e-100)
    inv = (z/np.sqrt(np.maximum(ev,floor))[:,None,:]) @ z.swapaxes(1,2)
    grad = 2.*cv/r - 2.*np.einsum('i,iab->ab',w,kv @ inv)/np.sqrt(r)
    return obj,grad


class Domain:
    def __init__(self,T,lam,H):
        r = len(lam)//2
        bound = float(lam[r-1])
        self.pos,self.neg = T[:,:r],T[:,r:]
        self.h = H
        self.r = r
        tol = 1.e-8*max(bound,1.e-12)
        d1,d2 = lam[:r]-bound,bound-lam[r:]
        self.live = (d2>tol)[:,None] & (d1>tol)[None,:]
        self.ratio = np.sqrt(np.maximum(d2,tol)[:,None]/np.maximum(d1,tol)[None,:])
        self.zero = np.zeros((r,r))
        self.start,_ = self.frame(self.zero)
        self.h0 = self.exposure(self.start)

    def frame(self,L):
        return signed_qr(self.pos+self.neg @ L)

    def project(self,L):
        j = np.where(self.live,L*self.ratio,0.)
        u,s,v = np.linalg.svd(j,full_matrices=False)
        return np.where(self.live,((u*np.minimum(s,.999)) @ v)/self.ratio,0.)

    def exposure(self,v):
        return float(np.sum(v*(self.h @ v)))

    def pullback(self,v,r,g):
        tangent = g-v @ (v.T @ g)
        # QR derivative for a right-orthogonally invariant objective.
        result = np.linalg.solve(r,(self.neg.T @ tangent).T).T
        return np.where(self.live,result,0.)

    def solve(self,params):
        l = self.zero.copy()
        accepted = 0
        for _ in range(16):
            v,r = self.frame(l)
            value,grad = criterion(v,params,True)
            d = -self.pullback(v,r,grad)
            g = self.pullback(v,r,2*self.h @ v)
            if np.linalg.norm(d)<=1.e-15:
                break
            # Only push inward near the active face. The feasibility test below
            # uses the actual trace, without a linear approximation.
            if self.exposure(v)>=self.h0*(1.-1.e-9) and np.linalg.norm(g)>1.e-18:
                g = g/np.linalg.norm(g)
                d -= max(0.,np.sum(g*d)+.05*np.linalg.norm(d))*g
            if np.linalg.norm(d)<=1.e-15:
                break
            d *= .25/np.linalg.norm(d)
            for j in range(13):
                candidate = self.project(l+d*(.5**j))
                v_new,_ = self.frame(candidate)
                if self.exposure(v_new)>self.h0:
                    continue
                new = criterion(v_new,params)
                if new<value-1.e-12*max(1.,abs(value)):
                    accepted += 1
                    l = candidate
                    break
            else:
                break
        v,_ = self.frame(l)
        op = float(np.linalg.norm(l*self.ratio,ord=2))
        assert op<=.99900001 and np.count_nonzero(l[~self.live])==0
        return v,dict(iterations=accepted,graph_norm=op,free_entries=int(self.live.sum()))


def verify_basis(baseline,x,S,H,jitter,threshold):
    base = np.sum((baseline @ H)*baseline)
    h = float(np.sum((x @ H)*x))
    denom = (x @ H) @ x.T + jitter*(x @ x.T)
    worst = smallest((x @ S) @ x.T,denom)
    movement = float(np.linalg.norm(x-baseline))
    leakage = float(np.linalg.norm(x-(x @ baseline.T) @ baseline))
    orth = float(np.max(np.abs(x @ x.T-np.eye(len(x)))))
    vals = dict(worst_ratio=worst/threshold,history_ratio=h/base,
                row_error=orth,displacement=movement,sine_F=leakage)
    assert np.isfinite(list(vals.values())).all()
    return vals


def feasible(c):
    return c['worst_ratio']>=1.-1.e-5 and c['history_ratio']<=1.+1.e-7 and c['row_error']<=2.e-5


def select(a,u,z,lam,s,h,jitter,c,t,p,seed):
    """u is d by 64. All feasibility checks use the dispatched FP32 rows."""
    r = len(a)
    threshold = lam[r-1]
    assert threshold>0 and (np.diff(lam)<=0.).all()
    domain = Domain(u.T @ z,lam,sym(u.T @ h @ u))
    k,active,stat = packet(c,t)
    targets = [terms(c,k,active,p,pooled) for pooled in (False,True)]
    def objective(x):
        v,_ = signed_qr(u.T @ x.T)
        return [criterion(v,par) for par in targets]
    baseline = objective(a)
    def certify(x):
        return verify_basis(a,x,s,h,jitter,threshold)
    basecheck = certify(a)
    assert feasible(basecheck),basecheck
    bases = {}
    rows = []
    for idx,arm in enumerate(('J','K','G')):
        if arm!='G':
            v,stats = domain.solve(targets[idx])
            candidate = aligned(u @ v,a)
            cert = certify(candidate)
            loss = objective(candidate)
            reject = 'accepted'
            if stats['iterations']==0:
                reject = 'no_step'
            elif not feasible(cert):
                reject = 'certificate'
            elif loss[idx]>=baseline[idx]:
                reject = 'objective'
            if reject!='accepted':
                candidate = a.copy()
        else:
            candidate = gauge(a,bases['J'],seed)
            stats = dict(iterations=0,graph_norm=0.,free_entries=0)
            reject = 'matched_rotation'
            assert abs(np.linalg.norm(candidate-a)-np.linalg.norm(bases['J']-a))<2.e-5
        cert = certify(candidate)
        assert feasible(cert),cert
        values = objective(candidate)
        if arm=='G':
            assert cert['sine_F']<1.e-5
        bases[arm] = candidate
        rows.append(dict(arm=arm,choice=reject,**stats,**stat,**cert,lambda32=float(threshold),
                         original_ratio=basecheck['worst_ratio'],client0=baseline[0],
                         client_value=values[0],client_drop=baseline[0]-values[0],
                         pooled0=baseline[1],pooled_value=values[1],pooled_drop=baseline[1]-values[1]))
    return bases,rows
