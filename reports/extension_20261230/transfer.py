"""Regression of teacher-vs-strongest-old margins onto stable classifier logits."""
import numpy as np


def array(x):
    return np.asarray(x, dtype=np.float64)


def roundtrip(x):
    return np.asarray(x,dtype=np.float32).astype(np.float64)


def center(x):
    return x-x.mean(axis=1,keepdims=True)


class Space:
    def __init__(self,weights,bias,old_means,old_within):
        m,cov=array(old_means),array(old_within)
        self.cut=len(m)
        a=array(weights)
        c=center(a.T)
        u=center(m @ a.T+array(bias))
        self.origin=u.mean(0)
        v=u-self.origin
        g=c.T @ cov @ c + v.T @ v / len(u)
        self.scale=np.sqrt(np.trace(g)/len(g))
        assert self.scale>0 and self.cut+20==len(a)
        self.G=np.eye(len(g)+1)
        self.G[:-1,:-1]=(g+g.T)*(.5/self.scale**2)
        assert np.linalg.eigvalsh(self.G).min()>=-1e-7

    def features(self,base):
        h=(center(array(base))-self.origin)/self.scale
        return np.column_stack([h,np.ones(len(h))])

    def relative(self,x):
        s=array(x)
        return s[:,self.cut:]-s[:,:self.cut].max(1,keepdims=True)

    def delta(self,base,teacher):
        y,x=self.relative(teacher),self.relative(base)
        return np.column_stack([y-x,y.max(1)-x.max(1)])

    def local(self,base,teacher):
        h=self.features(base)
        target=self.delta(base,teacher)
        # Count, symmetric upper triangle and full cross moment.
        return len(base),roundtrip(h.T @ h),roundtrip(h.T @ target)

    def fit(self,base,teacher,sizes):
        assert len(base)==len(teacher)==sum(sizes) and min(sizes)>=0
        boundaries=np.cumsum(sizes)[:-1]
        packets=[self.local(x,y) for x,y in zip(np.split(base,boundaries),np.split(teacher,boundaries),strict=True)]
        n=sum(s[0] for s in packets)
        X=sum(s[1] for s in packets)/n
        Y=sum(s[2] for s in packets)/n
        h=self.features(base)
        t=self.delta(base,teacher)
        # Accounting is for the sufficient statistics only, excluding the two classifiers.
        dim=h.shape[1]
        payload=len(sizes)*(8+4*(dim*(dim+1)//2+dim*t.shape[1]))
        def solve(g):
            lhs=X+g+.01*np.eye(dim)
            L=np.linalg.cholesky(lhs)
            z=roundtrip(np.linalg.solve(L.T,np.linalg.solve(L,Y)))
            assert np.linalg.norm(lhs @ z-Y)<1e-4*max(np.linalg.norm(Y),1.)
            return z
        full,free=solve(self.G),solve(0.)
        off=roundtrip(Y[-1,-1])
        def mean2(z):
            return float((z*z).mean())
        def risk(z):
            return float(np.trace(z.T @ self.G @ z)/z.shape[1])
        diag=dict(n=n,dim=dim,formal_q_bytes=payload,model_bytes=dim*20*4,
                  q_loss=mean2(t[:,:20]-(h @ full)[:,:20]),
                  zero_loss=mean2(t[:,:20]),q_mean_gap=float(off),
                  fitted_risk=risk(full[:,:20]),free_risk=risk(free[:,:20]),
                  gap_rmse=mean2(t[:,-1]-(h @ full)[:,-1])**.5)
        assert diag['fitted_risk']<=diag['free_risk']*1.0001+1e-8
        return full,free,float(off),diag

    def add(self,base,delta):
        z=array(base).copy()
        z[:,self.cut:]+=delta
        assert np.isfinite(z).all() and np.array_equal(z[:,:self.cut],base[:,:self.cut])
        return z

    def deploy(self,base,theta):
        # The activation is a class-centered vector of raw FF scores plus a bias.
        h=self.features(base)
        return self.add(base,h @ theta[:,:20])

    def dual(self,base,teacher):
        s=self.add(base,self.delta(base,teacher)[:,:20])
        cls=s.argmax(1)
        winner=teacher.argmax(1)
        assert np.array_equal(cls>=self.cut,winner>=self.cut)
        assert np.array_equal(cls[cls>=self.cut],winner[winner>=self.cut])
        return s
