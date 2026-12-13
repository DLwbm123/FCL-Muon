"""NumPy operators for constrained rotation, client scores and selection."""
import numpy as np


def plan(previous, updates, packets, weights, history, anchors=None):
    """One Q or V block, theoretical FP64 average. Inputs are in the shared A basis.
    previous is the within-task B at round start. updates are endpoint differences.
    packets and history are per-token means. A numerical tie is handled as a block.
    """
    b, d, c, p, h = [np.asarray(x, dtype=float) for x in
                      (previous, updates, packets, weights, history)]
    assert d.shape == (len(p), *b.shape) and c.shape == (len(p), b.shape[1], b.shape[1])
    assert np.all(p >= 0) and abs(p.sum()-1) < 1e-12
    assert np.allclose(c, c.transpose(0,2,1)) and np.allclose(h,h.T)
    f = np.einsum('k,kij->ij', p, d)
    mean = np.einsum('k,kij->ij', p, c)
    k = np.einsum('k,kij->ij', p, (d-f) @ (c-mean))
    if anchors is not None:
        f_deploy, w_deploy = anchors
        assert np.max(np.abs(f_deploy-f)) < 1e-6
        f = f_deploy
    ev, q = np.linalg.eigh(mean)
    if ev[0] <= len(ev)*np.finfo(float).eps*ev[-1]:
        return f, mean, k, None, []
    root = q / np.sqrt(ev)[None,:]
    hv, z = np.linalg.eigh(root.T @ h @ root)
    assert hv[0] >= -1.e-10 * max(1.,abs(hv[-1]))
    v = root @ z
    r = v.shape[1]
    # A repeated eigenspace is one matrix in its Frobenius geometry.
    splits = np.flatnonzero(np.diff(hv) > 1e-12*max(1., float(hv[-1])))+1
    blocks = []
    for idx in np.split(np.arange(r), splits):
        g = v[:,idx]
        b0, f0 = b @ mean @ g, f @ mean @ g
        correction = k @ g if anchors is None else (w_deploy-f) @ mean @ g
        inner = lambda x,y: np.vdot(x,y).real
        norm = np.linalg.norm
        def reject(x,direction):
            z = inner(direction,direction)
            return x-direction*(inner(x,direction)/z) if z else x.copy()
        t = reject(f0,b0)
        if norm(t) <= 1.e-12*max(1.,norm(f0)):
            continue
        u = reject(reject(correction,b0),t)
        if norm(u) <= 1.e-12*max(1.,norm(correction),norm(f0)):
            continue
        # Projection of W on the active plane, angle measured from t.
        parallel = inner(f0+correction,t)/norm(t)
        phi = min(np.pi/2, np.arctan2(norm(u),parallel))
        eta = 1/(1+max(0.,np.mean(hv[idx])))
        blocks.append((g,t,u*(norm(t)/norm(u)),phi,eta))
    return f, mean, k, v, blocks


def apply(op,theta):
    """Only the angular coefficients change. Either or both may be zero."""
    f, _, _, _, blocks = op
    x,y = theta
    assert 0 <= x <= 1 and 0 <= y <= 1
    out = f.copy()
    for v,t,u,phi,eta in blocks:
        angle = phi*(x*eta+y*(1-eta))
        out += ((np.cos(angle)-1)*t+np.sin(angle)*u) @ v.T
    return out


def margins(w,b,mu_old,old_cov,counts):
    """old_cov is a regularized, transported, within-old proxy, not pooled new data.
    The returned scale matrix, reverse distances and scores can be sent to clients.
    """
    w,b = np.asarray(w),np.asarray(b)
    o = len(mu_old)
    assert o>0 and len(w)>o and len(counts)==o
    diff = w[o:,None,:]-w[None,:,:]
    var = np.sum((diff@old_cov)*diff,axis=2)
    var[np.arange(len(w)-o),o+np.arange(len(w)-o)] = 1.
    if np.any(var<=1e-20):
        raise ValueError('Indistinguishable pair, return the original update.')
    sd = np.sqrt(var)
    rev = (-(diff[:,:o]*mu_old[None]).sum(-1)-b[o:,None]+b[None,:o])/sd[:,:o]
    risk = (1/(1+np.maximum(rev,0.)**2)).sum(0) @ counts / np.sum(counts)
    return sd,rev,risk


def client(scores, y, sd, rev, rev0):
    """Per-image values remain on the client. y uses global class IDs."""
    o = rev.shape[1]
    row = np.arange(len(y))
    assert np.all(y>=o) and np.all(y<scores.shape[1])
    dist = (scores[row,y,None]-scores)/sd[y-o]
    dist[row,y] = np.inf
    dist[:,:o] -= np.maximum(rev0-rev,0.)[y-o]
    margin = dist.min(1)
    value = .5*(1+margin/np.hypot(1.,margin))
    correct = scores.argmax(1)==y
    within = scores[:,o:].argmax(1)+o==y
    return value, within & ~correct, correct


def local_terms(base, test):
    """Columns of test are actual scores after each rebuild, before aggregation."""
    z, stolen, correct = base
    a = np.asarray(test)-z[:,None]
    a[correct] = np.minimum(a[correct],0.)
    a[~(correct | stolen)] = 0.
    target = (1-z)*stolen
    return a.T@a/len(z), a.T@target/len(z)


def confirm_change(base, actual):
    """One scalar per client, negative means a lower actual Q objective."""
    g,q = local_terms(base,np.asarray(actual)[:,None])
    return float(g[0,0]-2*q[0])


def accept(changes, weights, original_risk, actual_risk):
    """A failed held-in check selects FedAvg, without a search on V."""
    return bool(np.dot(changes,weights)<-1e-12 and actual_risk<=original_risk+1e-12)


def solve(g, q, risk_slope):
    """Minimize x'Gx - 2q'x in the unit square with risk_slope'x <= 0.
    Deterministic smallest-norm tie break. Include all boundaries and intersections.
    """
    g,q,risk_slope = map(lambda a: np.array(a,dtype=float),[g,q,risk_slope])
    assert g.shape==(2,2) and np.linalg.eigvalsh(g).min()>=-1e-12
    if np.linalg.norm(risk_slope):
        risk_slope /= np.linalg.norm(risk_slope)
    normals = np.array([[1,0],[-1,0],[0,1],[0,-1],risk_slope],dtype=float)
    rhs = np.array([1,0,1,0,0],dtype=float)
    feasible = [np.zeros(2)]
    def add(x):
        if np.all(normals @ x <= rhs+1e-12):
            feasible.append(np.clip(x,0.,1.))
    add(np.linalg.pinv(g,rcond=1.e-13)@q)
    for i,(a,b) in enumerate(zip(normals,rhs)):
        if not a@a:
            continue
        base = a*(b/(a@a))
        v = np.array([-a[1],a[0]])
        add(base)
        if v@g@v > 1e-18:
            add(base+v*(v@(q-g@base)/(v@g@v)))
        for j in range(i):
            block = normals[[j,i]]
            if abs(np.linalg.det(block))>1e-14:
                add(np.linalg.solve(block,rhs[[j,i]]))
    loss = lambda x: x@g@x - 2*x@q
    best = min(map(loss,feasible))
    return min((x for x in feasible if loss(x)<=best+1e-14),key=lambda x:x@x)


def common(g, q, risk_slope):
    """Same objective and guard on the diagonal of the unit square."""
    den, num = np.sum(g), np.sum(q)
    if np.sum(risk_slope)>0 or den<=1e-18:
        return np.zeros(2)
    x = np.clip(num/den,0.,1.)
    return np.repeat(x if 2*num*x-den*x*x>1e-14 else 0.,2)
