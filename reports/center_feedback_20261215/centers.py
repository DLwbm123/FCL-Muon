"""Training-side geometry. Calculations in normalized feature coordinates, float64."""
import torch
from torch.nn.functional import one_hot, softplus


def response(x, labels, old, basis, weights):
    """P -> movement of global centers. The ridge and all weights use the source."""
    n,d=x.shape
    cut=len(old)
    assert weights.shape==(n,) and basis.shape[0]==d and min(weights)>0
    h=x@basis
    total=weights.sum()
    hc=h-(weights@h)/total
    gram=hc.T@(weights[:,None]*hc)
    ridge=.1*gram.trace()/(total*h.shape[1])+1.e-6
    cov=gram+(total*ridge)*torch.eye(h.shape[1],dtype=x.dtype)
    p=(old@basis-(weights@h)/total)@torch.linalg.solve(cov,hc.T)
    old_map=weights[None,:]*(p+1./total)
    ids=labels-cut
    new=one_hot(ids,num_classes=20).T.double()
    assert min(new.sum(1))>0
    a=torch.cat((old_map,new/new.sum(1,keepdim=True)))
    err=float((a.sum(1)-1.).abs().max())
    assert torch.isfinite(a).all() and err<1.e-8
    return a,err


def compact_error(sample, old, basis, weights, vs, actual):
    """Verify the additive 20+1+64 row representation against the explicit adjoint."""
    cut=len(old)
    n=sum(w.sum() for w in weights)
    local=[z.double()@basis for z,_ in sample]
    avg=sum(w@h for w,h in zip(weights,local,strict=True))/n
    gram=sum((h-avg).T@(w[:,None]*(h-avg)) for w,h in zip(weights,local,strict=True))
    reg=.1*gram.trace()/(64*n)+1.e-6
    cov=gram+n*reg*torch.eye(64,dtype=gram.dtype)
    old_rows=old@basis-avg
    packets=[torch.cat((v[cut:],v[:cut].sum(0,keepdim=True),old_rows.T@v[:cut])) for v in vs]
    pooled=sum(packets)
    assert pooled.shape==(85,768)
    counts=sum(torch.bincount(y-cut,minlength=20) for _,y in sample)
    current=pooled[:20]/counts[:,None]
    intercept=pooled[20]/n
    coeff=torch.linalg.solve(cov,pooled[21:])
    result=[current[y-cut]+w[:,None]*(intercept+(h-avg)@coeff)
            for (_,y),w,h in zip(sample,weights,local,strict=True)]
    goal=torch.cat(actual)
    error=float((torch.cat(result)-goal).norm()/goal.norm())
    assert error<1.e-7
    return error


def closest(z,y,mu,w):
    """Closest signed non-true-class bisector. The metric w is held fixed here."""
    h=mu@w
    diag=(h*mu).sum(1)
    dist2=diag[:,None]+diag[None,:]-2.*(h@mu.T)
    dist2.fill_diagonal_(torch.inf)
    assert torch.min(dist2)>1.e-20
    logits=z@h.T-.5*diag
    gap=(logits.gather(1,y[:,None])-logits)/dist2[y].sqrt()
    gap.scatter_(1,y[:,None],torch.inf)
    dist,ids=gap.min(1)
    assert (ids!=y).all() and dist.isfinite().all()
    return ids,dist,logits.argmax(1)==y


def values(z,y,mu,w,rivals):
    delta=mu[y]-mu[rivals]
    normal=delta@w
    span=(normal*delta).sum(1).sqrt()
    assert span.min()>1.e-10 and span.isfinite().all()
    distance=((z-(mu[y]+mu[rivals])*.5)*normal).sum(1)/span
    return -softplus(-distance)


def operator(z,y,mu,w):
    ids,m,h=closest(z,y,mu,w)
    u=-softplus(-m)
    assert (u-values(z,y,mu,w,ids)).abs().max()<1.e-7
    return dict(utility=float(u.mean()),nearest_old=int((ids<len(mu)-20).sum()),
                mean_distance=float(m.mean()),ties=int((m.abs()<=1.e-10).sum())),h


def gradients(q,mu,w):
    """u vectors per query and v matrices per client; common divisor over all Q."""
    den=sum(len(x) for x,_ in q)
    params=mu.detach().requires_grad_(True)
    gs,vs,ids=[],[],[]
    hit=old=ties=0
    for z,y in q:
        other,dist,h=closest(z,y,mu,w)
        ties+=int((dist.abs()<=1.e-10).sum())
        assert not (((dist>0)!=h) & (dist.abs()>1.e-10)).any()
        old+=int((other<len(mu)-20).sum())
        hit+=int(h.sum())
        with torch.enable_grad():
            x=z.detach().requires_grad_(True)
            u=values(x,y,params,w,other).sum()/den
            g,v=torch.autograd.grad(u,(x,params))
        assert g.isfinite().all() and v.isfinite().all()
        gs.append(g)
        vs.append(v)
        ids.append(other)
    return gs,vs,ids,dict(q_n=den,q_hits=hit,nearest_old=old,near_zero=ties)


def pullbacks(gs,vs,a,psizes):
    """Apply the transpose, separately retaining the local and remote terms."""
    cut=len(vs[0])-20
    total=sum(vs)
    out={arm:[] for arm in ('H','L','S','W')}
    for tk,v in zip(a.split(psizes,dim=1),vs,strict=True):
        remote=total-v
        other=torch.cat([r.roll(shifts=1,dims=0) for r in (remote[:cut],remote[cut:])])
        out['H'].append(tk.T@total)
        out['L'].append(tk.T@v)
        out['S'].append(tk.T@(v+other))
        out['W'].append(tk[cut:].T@total[cut:])
    both=torch.cat(gs+out['H'])
    err=float(both.sum(0).norm()/both.norm())
    assert torch.isfinite(both).all() and err<1.e-7
    return out,err


def derivative_check(a,q,mu,w,gs,ps,ids):
    """Two-sided feature perturbation with competitors fixed at their base values."""
    rng=torch.Generator().manual_seed(20261215)
    draw=lambda dims:torch.randn(dims,dtype=mu.dtype,generator=rng)/mu.shape[1]**.5
    dz=draw((a.shape[1],mu.shape[1]))
    z,y=[torch.cat(e) for e in zip(*q,strict=True)]
    dx=draw(z.shape)
    dc=a@dz
    rival=torch.cat(ids)
    def score(eps):
        return values(z+eps*dx,y,mu+eps*dc,w,rival).mean()
    step=1.e-6
    fd=(score(step)-score(-step))/(2.*step)
    actual=(torch.cat(gs)*dx).sum()+(torch.cat(ps)*dz).sum()
    err=float(abs(fd-actual)/max(1.,abs(fd),abs(actual)))
    assert err<1.e-5,(err,fd,actual)
    return err


def selftest():
    with torch.no_grad():
        gen=torch.Generator().manual_seed(20261215)
        rand=lambda n,d:torch.randn((n,d),generator=gen,dtype=torch.float64)
        d=13
        x=rand(60,d)
        y=torch.arange(3,23).repeat(3)
        old=rand(3,d)
        basis=rand(d,6)
        weights=rand(60,1).ravel().exp()
        a,err=response(x,y,old,basis,weights)
        mu=torch.cat((old,a[3:]@x))
        b=rand(d,d)
        w=b@b.T+.1*torch.eye(d)
        q=[(rand(15,d),y[:15]),(rand(11,d),y[28:39])]
        gs,vs,ids,info=gradients(q,mu,w)
        ps,flat=pullbacks(gs,vs,a,[17,43])
        diff=derivative_check(a,q,mu,w,gs,ps['H'],ids)
        assert (torch.cat(ps['L'])-torch.cat(ps['H'])).norm()>1.e-6
        assert (torch.cat(ps['S'])-torch.cat(ps['H'])).norm()>1.e-6
        # Reassignment preserves the full feedback while changing the local-only control.
        moved,_=pullbacks(gs,vs[::-1],a,[17,43])
        assert torch.allclose(torch.cat(ps['H']),torch.cat(moved['H']))
        assert (torch.cat(moved['L'])-torch.cat(ps['L'])).norm()>1.e-6
        return err,flat,diff
