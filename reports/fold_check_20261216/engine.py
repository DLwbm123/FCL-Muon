"""Numerical reference for a proposed two-group spectral adaptation rule.

NumPy only. Running the file checks synthetic algebra; no model, images, network
or stochastic optimization required. Matrix shape is observations x features.
A state is (X.T @ X, X.T @ Y, counts); Y is uncentered one-hot in the current
all-seen label vocabulary. Zero-pad B and counts of prior stages on arrival.
Store cumulative and current states separately for each of two folds.
"""
import numpy as np


def state(x, y):
    return x.T.dot(x), x.T.dot(y), y.sum(axis=0)


def add(a, b):
    return tuple(x+y for x, y in zip(a,b))


def extend(a, extra):
    g, b, c = a
    return g, np.pad(b, ((0,0),(0,extra))), np.pad(c, (0,extra))


def contrast(c):
    """Orthonormal Helmert contrasts. No constant direction."""
    t = np.zeros((c,c-1))
    for j in range(1,c):
        t[:j,j-1] = 1 / np.sqrt(j*(j+1))
        t[j,j-1] = -j*t[0,j-1]
    return t


def ridge_pair(s, base_dim, penalty):
    g,b,c = s
    assert penalty>0 and 0<base_dim<len(g) and c.sum()>0
    b = b @ contrast(len(c))
    a = g + penalty*c.sum()*np.eye(len(g))
    w0 = np.zeros_like(b)
    w0[:base_dim] = np.linalg.solve(a[:base_dim,:base_dim], b[:base_dim])
    return w0, np.linalg.solve(a, b)


def benefit(s, pair):
    """Unnormalized held-out sum. Use per-group sample count after pooling folds."""
    g,b,c = s
    b = b @ contrast(len(c))
    w0,w1 = pair
    x = w0-w1
    ans = w0.T @ g @ w0 - w1.T @ g @ w1 - b.T @ x - x.T @ b
    return .5*(ans + ans.T)


def crossfit(folds, base_dim, penalty):
    """Each of two folds contains (old_state, new_state)."""
    full = [add(*fold) for fold in folds]
    models = [ridge_pair(s, base_dim, penalty) for s in full]
    matrices=[]
    for group in range(2):
        count = sum(fold[group][2].sum() for fold in folds)
        assert count>0
        m = sum(benefit(folds[i][group],models[1-i]) for i in range(2))
        matrices.append(m/count)
    return matrices, ridge_pair(add(*full), base_dim, penalty)


def solve(old, new, max_rank, tol=1e-10, exact_rank=None, info_one=None):
    """Maximize min(tr(P old),tr(P new)) over orthogonal projectors, rank <= cap.
    For each integer rank, minimize the convex top-eigenvalue sum in 1D.
    Interpolate inside a cutoff tie, never between projectors of distinct ranks.
    Return the actual projector and a numerical primal/dual bracket.
    """
    assert old.shape==new.shape and old.shape[0]==old.shape[1]
    assert np.allclose(old,old.T) and np.allclose(new,new.T)
    n=len(old)
    d=old-new
    scale=max(np.linalg.norm(old,2), np.linalg.norm(new,2), 1.e-16)
    one=old/scale
    two=new/scale
    slope=d/scale
    best=ub=0.
    chosen=np.zeros_like(old,dtype=float)
    info={'rank':0,'alpha':None}
    if exact_rank is not None and exact_rank>0:
        best=ub=-np.inf
    ranks=range(1,min(max_rank,n)+1) if exact_rank is None else ([exact_rank] if exact_rank else [])
    for q in ranks:
        lo,hi=0.,1.
        for j in range(69):
            a=0. if j==0 else 1. if j==1 else (lo+hi)/2
            vals,vecs=np.linalg.eigh(a*one+(1-a)*two)
            cut=vals[-q]
            fixed=vecs[:,vals>cut+tol]
            tied=vecs[:,np.abs(vals-cut)<=tol]
            k=q-fixed.shape[1]
            sd,rot=np.linalg.eigh(tied.T@slope@tied)
            v=tied@rot
            off=np.einsum("ik,ik->",fixed,slope.dot(fixed)) if fixed.size else 0.
            left=off+sd[:k].sum()
            right=off+sd[-k:].sum()
            bound=float(vals[-q:].sum()*scale)
            if j==0 and right>=0:
                use=v[:,-k:]
                break
            if j==1 and left<=0:
                use=v[:,:k]
                break
            if left<=0<=right or abs(right-left)<tol and abs(right)<tol or j==68:
                t=np.clip(-left/(right-left),0.,1.) if right>left else 0.
                # Rotate unmatched eigenvectors. Shared columns enter once.
                m=min(k,v.shape[1]-k)
                rotated=np.sqrt(1-t)*v[:,:m]+np.sqrt(t)*v[:,v.shape[1]-m:]
                use=np.column_stack((rotated,v[:,m:k]))
                break
            if right<0:
                lo=a
            else:
                hi=a
        u=np.column_stack((fixed,use))
        assert u.shape==(n,q)
        proj=u@u.T
        val=float(min((old*proj).sum(),(new*proj).sum()))
        if q==1 and info_one is not None:
            info_one.append(val)
        ub=max(ub,bound)
        if val>best:
            best=val
            chosen=proj
            info={'rank':q,'alpha':a}
    info.update(gain_old=float((old*chosen).sum()),gain_new=float((new*chosen).sum()),
                value=best,upper=ub,duality_gap=max(ub-best,0.))
    return chosen,info


def fit(folds,base_dim,penalty,cap):
    (a,b),(w0,w1)=crossfit(folds,base_dim,penalty)
    q,info=solve(a,b,cap)
    w=w0+(w1-w0)@q
    return w@contrast(w.shape[1]+1).T,info


def decompose(folds, pair, group=None):
    """Cross-risk = same-data risk of mean coefficients + correction.
    pair: [coefficient matrix trained on fold A, coefficient trained on B].
    group None: equal weights of full fold risks. Otherwise count-weight group.
    """
    sides = [add(*f) if group is None else f[group] for f in folds]
    mu = (pair[0]+pair[1])/2
    diff = (pair[0]-pair[1])/2
    h = contrast(mu.shape[1]+1)
    total = sum(s[2].sum() for s in sides)
    parts=[]
    for sign, (g,b,c) in zip([1.,-1.], sides):
        divisor = 2*c.sum() if group is None else total
        b = b.dot(h)
        gg=g/divisor
        gl=sign*(b-g.dot(mu))/divisor
        t=mu-sign*diff
        def risk(w):
            bw=b.T.dot(w)
            return (h.T.dot(c[:,None]*h) - bw - bw.T + w.T.dot(g.dot(w)))/divisor
        parts.append((risk(t),risk(mu),gg,gl))
    cv,base,gram,linear=[a+b for a,b in zip(*parts)]
    dev=diff.T.dot(gram.dot(diff))
    cross=diff.T.dot(linear)
    return cv, base, dev, cross+cross.T, gram, diff


def verify():
    rng=np.random.default_rng(21)
    c,z,d=7,5,13
    h=contrast(c)
    assert np.allclose(h@h.T,np.eye(c)-np.ones((c,c))/c)
    folds=[]
    raw=[]
    for i in range(2):
        rows=[]
        records=[]
        for inds in [np.arange(4),np.arange(4,c)]:
            x=rng.normal(size=(58+i*(7 if inds[0]==0 else 14),d))
            y=np.eye(c)[rng.choice(inds,len(x))]
            rows.append(state(x,y))
            records.append((x,y@h))
        folds.append(rows)
        raw.append(records)
    for f,r in zip(folds,raw):
        for (g,bb,ct),(xx,yy) in zip(f,r):
            np.testing.assert_allclose(g, np.einsum("ij,ik->jk",xx,xx),atol=1e-10)
            np.testing.assert_allclose(bb.dot(h), np.einsum("ij,ik->jk",xx,yy),atol=1e-10)
    w0,w1=ridge_pair(add(*folds[0]),z,.1)
    x,y=raw[1][0]
    e0,e1=y-x@w0,y-x@w1
    m=benefit(folds[1][0],(w0,w1))
    gram_error=np.max(np.abs(m-(e0.T@e0-e1.T@e1)))
    u=np.linalg.qr(rng.normal(size=(c-1,3)))[0]
    p=u@u.T
    mixed=w0+(w1-w0)@p
    diff=abs(np.sum(e0**2)-np.sum((y-x@mixed)**2)-np.trace(p@m))
    g,b,ct=add(*folds[0])
    grad=(g+ct.sum()*.1*np.eye(d))@mixed-b@h
    kkt=max(np.linalg.norm(grad[:z]),np.linalg.norm(grad[z:]@p),np.linalg.norm(mixed[z:]@(np.eye(c-1)-p)))
    print('error_gram_max_abs',gram_error,'gain_identity_abs',diff,'stationarity_residual',kkt)
    assert max(gram_error,diff,kkt)<1e-10
    twins=[ridge_pair(add(*f),z,.1) for f in folds]
    top=0.
    for arm in range(2):
        for group in [None,0,1]:
            cv,base,dev,lin,gram,delta=decompose(folds,[v[arm] for v in twins],group)
            top=max(top,np.max(np.abs(cv-base-dev-lin)))
            if group is None:
                penalty=delta.T.dot((3*gram+2*.1*np.eye(d)).dot(delta))
                top=max(top,np.max(np.abs(cv-base-penalty)))
    print('decomposition_max_abs',top)
    assert top<1.e-10
    # Outputs: rank-zero case, fractional mixing tie, and strictly useful proper subspace.
    fixed=[(np.diag([1.,-2.]),np.diag([-1.,-1.]),1,0.),
           (np.diag([1.,0.]),np.diag([0.,1.]),1,.5),
           (np.diag([2.,-3.]),np.diag([1.,-1.]),2,1.),
           (np.diag([3.,1.,0.,0.]),np.diag([0.,0.,1.,3.]),3,3.5)]
    worst=0.
    for a,b,cap,target in fixed:
        p,info=solve(a,b,cap)
        assert abs(info['value']-target)<1e-8,info
        assert np.linalg.norm(p@p-p)<1e-9
        print('known optimum',target,'computed',round(info['value'],10),'rank',info['rank'])
    for idx in range(32):
        n=2+idx%9
        a,b=rng.normal(size=(2,n,n))
        a=a+a.T
        b=b+b.T
        p,info=solve(a,b,1+idx%n)
        worst=max(worst,info['duality_gap'])
        assert np.linalg.norm(p@p-p)<1e-8 and abs(info['value']-info['upper'])<1e-7,info
    print('largest_numeric_gap_32_cases',worst)
    wout,stats=fit(folds,z,.1,3)
    assert wout.shape==(d,c) and np.linalg.matrix_rank(wout[z:],tol=1.e-9)<=3
    print('synthetic_end_to_end_ok',wout.shape)
    for correlations in [(.5,.5),(1.,0.)]:
        a,b=correlations
        g=((a*b-a*a/4)+(a*b-b*b/4))/2
        print('two_client_gain',correlations,g)
    # Lower squared loss but lower accuracy. Both examples have target +1.
    for preds in ([.01,.01],[1.,-.01]):
        print('example',preds,'loss',np.mean((1-np.array(preds))**2),'accuracy',np.mean(np.array(preds)>0))


if __name__=='__main__':
    verify()
