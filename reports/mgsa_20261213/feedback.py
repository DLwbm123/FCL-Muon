"""The selector receives current support-side scores only. No evaluator metrics."""
import numpy as np
from geometry import local_terms, common, solve, confirm_change, accept
from criteria import TOL

SIDES=('dual','single')


def vector(base,proposal,side):
    return np.array([-confirm_change(f[side],d[side][0])
                     for f,d in zip(base,proposal,strict=True)])


def terms(base,cur,hist,side):
    a,b,c=([v[side] for v in arm] for arm in (base,cur,hist))
    obs=[local_terms(x,np.column_stack((y[0],z[0]))) for x,y,z in zip(a,b,c,strict=True)]
    return np.stack([x[0] for x in obs]),np.stack([x[1] for x in obs])


def pack(g,q):
    return dict(g00=g[0,0],g01=g[0,1],g11=g[1,1],q0=q[0],q1=q[1])


class Selector:
    def __init__(self,weights,qdata,risks):
        self.r0=risks['F']
        self.ell=np.array([risks[k]-self.r0 for k in ('current','history')])
        self.weights=weights
        self.table,self.diagnostics=[],[]
        self.suggest,self.system,self.outcome={},{},{}
        self.target=sum(int(z['dual'][1].sum()) for z in qdata['F'])
        for side in SIDES:
            gs,qs=terms(qdata['F'],qdata['current'],qdata['history'],side)
            for k,(g,q) in enumerate(zip(gs,qs,strict=True)):
                self.table.append(dict(slot=k,side=side,weight=weights[k],**pack(g,q)))
            g,q=np.einsum('i,ijk->jk',weights,gs),weights@qs
            self.system[side]=(g,q)
            w=np.linalg.eigvalsh(g)
            self.diagnostics.append(dict(side=side,**pack(g,q),ell0=self.ell[0],ell1=self.ell[1],
                target=self.target,cond=w[-1]/w[0] if w[0]>0 else None,
                cosine=g[0,1]/np.sqrt(g[0,0]*g[1,1]) if min(g.diagonal())>0 else None))
            if side=='dual':
                self.suggest['common_raw']=common(g,q,self.ell)
                self.suggest['raw']=solve(g,q,self.ell)
            else:
                self.suggest['one_raw']=solve(g,q,self.ell)
        for name,u in self.suggest.items():
            assert np.isfinite(u).all() and self.ell@u <=1e-12
            if not self.target:
                assert not u.any()

    def predictions(self,u):
        if u is None:
            return dict(dual_pred=None,single_pred=None,risk_pred=None)
        u=np.asarray(u)
        scores={s+'_pred':float(2*q@u-u@g@u) for s,(g,q) in self.system.items()}
        return dict(**scores,risk_pred=-float(self.ell@u))

    def confirm(self,raw,qdata,risks):
        side='single' if raw=='one_raw' else 'dual'
        u=self.suggest[raw]
        gain=vector(qdata['F'],qdata[raw],side)
        observed=self.weights@gain
        fail_q=observed<=TOL
        fail_r=risks[raw]>self.r0+TOL
        ok=accept(-gain,self.weights,self.r0,risks[raw])
        assert ok == (not fail_q and not fail_r)
        code=('accepted' if ok else 'empty' if not self.target else 'zero' if not u.any()
              else 'both' if fail_q and fail_r else 'risk' if fail_r else 'gain')
        self.outcome[raw]=code
        return u if ok else np.zeros(2)
