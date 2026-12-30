"""Small CPU checks of affine composition, pooled packets, and covariance accounting."""
import numpy as np
import maps as m


def main():
    gen=np.random.default_rng(195)
    d,q=24,5
    r=np.linalg.qr(gen.standard_normal((d,q)))[0]
    z=gen.standard_normal((61,d))
    x=z/np.linalg.norm(z,axis=1)[:,None]
    labels=np.arange(len(x))%4
    u=gen.normal(0,.07,size=(d,q))
    v=gen.normal(0,.08,size=(d,q))
    a=gen.normal(0,.012,size=d)
    b=gen.normal(0,.05,size=d)
    truth=m.affine(m.affine(x,r,(u,a)),r,(v,b))
    pair=m.compose((u,a),(v,b),r)
    assert np.allclose(truth,m.affine(x,r,pair))
    y=m.affine(x,r,(u,a))
    y=y/np.linalg.norm(y,axis=1)[:,None]
    ids=[np.arange(1),np.arange(1,18),np.arange(18,61)]
    stats=m.pool([m.packet(x[g],y[g],r) for g in ids])
    h=x@r
    design=h-h.mean(0)
    delta=y-x
    reg=.1*np.trace(stats[2])/q+1.e-6
    fit=m.direct(stats,(v,b),'Cross')
    expected_u=np.linalg.solve(design.T@design+len(h)*reg*np.eye(q),
                       design.T@(delta-delta.mean(0))+len(h)*reg*v.T).T
    expected_b=delta.mean(0)-expected_u@h.mean(0)
    assert np.max(np.abs(fit[0]-expected_u))<1e-6
    assert np.max(np.abs(fit[1]-expected_b))<1e-6
    packets=[m.local_within(x[g],y[g],labels[g],r) for g in ids]
    w,cov,extra=m.within(packets)
    info=m.diagnostic(x,y,labels,r,w,cov)
    assert info['ignored_cross']>1e-5 and info['residual_error']<1e-5

    def agg(feat):
        centers=np.stack([feat[labels==k].mean(0) for k in range(4)])
        res=feat-centers[labels]
        return centers,res.T@res

    try:
        m.budget(np.ones(2),np.ones((2,d)))
    except AssertionError:
        pass
    else:
        raise AssertionError('infeasible means should be reported')
    history=m.History(r)
    old=None
    n=np.bincount(labels)
    for t in range(1,5):
        mu,sc=agg(y)
        total=np.tile(n,t)
        step=np.eye(d)+u@r.T
        if old is not None:
            sc+=step@old@step.T
            mu=np.vstack((m.affine(prev,r,(u,a)),mu))
        means,info=history.update(mu,total,old,sc,(step,a,step,a),
                     [x[g] for g in ids],[y[g] for g in ids],[labels[g] for g in ids],
                     [[x[g] for g in ids] for _ in range(t-2)])
        if t>1:
            assert info['chain_error']<1e-9 and info['past_pairs']==t-2
            for k,v0 in [('Budget','Chain'),('CrossBudget','Cross')]:
                expected=m.budget(total,means[v0])
                assert abs(np.trace(history.scatter[k])-expected)<1e-7
        old,prev=sc,mu
    print('moment and affine checks passed')


if __name__=='__main__':
    main()
