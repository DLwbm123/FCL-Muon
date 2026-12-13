"""Small deterministic algebra checks only. No image, server, optimizer or checkpoint."""
import json
import numpy as np
from geometry import plan, apply, margins, client, local_terms, solve, confirm_change, accept


def run():
    rng = np.random.default_rng(1213)
    norms = np.linalg.norm
    err = {}
    def near(key,a,b,tol=2.e-9):
        delta = float(norms(a-b)/max(1.,norms(b)))
        assert delta<tol,(key,delta)
        err[key] = max(err.get(key,0.),delta)
    p = np.array([.07,.13,.31,.49])
    for rep in range(8):
        n,r = 16,6
        b = np.zeros((n,r)) if rep%2==0 else rng.normal(size=(n,r))
        d = rng.normal(size=(4,n,r))
        x = rng.normal(size=(4,11,r))
        c = (x.transpose(0,2,1)@x)/11
        z = rng.normal(size=(10,r))
        h = z.T@z/10
        if rep>=6:
            h = 2.*np.einsum('k,kij->ij',p,c)
        op = plan(b,d,c,p,h)
        f,m,k,v,blocks = op
        assert len(blocks)==(1 if rep>=6 else r)
        w = f + np.linalg.solve(m,k.T).T
        proj = np.vdot(f,w)/np.vdot(f,f)
        u = w-proj*f
        near('regression',w@m,np.einsum('k,kij->ij',p,d@c))
        near('whitening',v.T@m@v,np.eye(r))
        for g,_,unit,_,_ in blocks:
            near('tangent_from_U',np.vdot(u@m@g,unit),np.vdot(k@g,unit))
        fit = lambda y: float(np.sum(p[:,None,None]*((y-d)@c)*(y-d)))
        energy = lambda y,j: np.vdot(y@j,y)
        o = np.linalg.qr(rng.normal(size=(r,r)))[0]
        rotated = plan(b@o,d@o,o.T@c@o,p,o.T@h@o)
        for coeff in ((0,0),(.63,.11),(1,0),(0,1),(1,1)):
            y = apply(op,coeff)
            near('coordinate_change',apply(rotated,coeff),y@o)
            assert fit(y)<=fit(f)+1e-10
            if coeff==(1,1):
                assert fit(y)<fit(f)-1e-5
            for label,j in [('current',m),('past',h)]:
                near(label+'_increment',energy(y,j),energy(f,j))
                near(label+'_cumulative',energy(b+y,j),energy(b+f,j))
            for g,*_ in blocks:
                near('response_norm',norms(y@m@g),norms(f@m@g))
                near('cross_term',np.vdot(b@m@g,y@m@g),np.vdot(b@m@g,f@m@g))
        # Identical client statistics, identical updates, singular C and full cancellation.
        for dd,cc in [(d,np.repeat(c[:1],4,0)),(np.repeat(d[:1],4,0),c),
                      (d,0*c),(np.stack([d[0],-d[0],d[2],-d[2]]),c)]:
            op0 = plan(b,dd,cc,np.ones(4)*.25,h)
            near('degenerate_fallback',apply(op0,[1,1]),op0[0])
        # Generalized response preservation does not secure a physical norm or the right Gram.
        if rep==1:
            assert norms(y.T@y-f.T@f)>1e-5 and abs(norms(y)-norms(f))>1.e-6
    # Two classes in one dimension. A logit offset on the new class alone flips
    # the prediction for x=.8 but should earn no improvement in the credited gap.
    def pair(y,x,offset=0.,old=None):
        w = np.array([[0.],[y]])
        bias = np.array([0.,-y*y/2+offset])
        s,r,risk = margins(w,bias,np.zeros((1,1)),np.eye(1),np.ones(1))
        return client(np.array([[x]])@w.T+bias,np.array([1]),s,r,r if old is None else old),r,float(risk)
    first,base,risk0 = pair(2.,.8)
    bias,_,risk_shift = pair(2.,.8,.6,old=base)
    sep,_,risk_wide = pair(2.4,1.4,old=base)
    assert first[1][0] and not first[2][0] and bias[2][0] and sep[2][0]
    near('logit_shift',bias[0],first[0])
    assert sep[0][0]>first[0][0] and risk_wide<risk0<risk_shift
    assert accept([confirm_change(first,sep[0])],[1.],risk0,risk_wide)
    assert not accept([confirm_change(first,bias[0])],[1.],risk0,risk_shift)
    assert not accept([confirm_change(first,sep[0])],[1.],risk0,risk_shift)
    G,q = local_terms(first,np.column_stack([bias[0],sep[0]]))
    near('select_separation',solve(G,q,[risk_shift-risk0,risk_wide-risk0]),np.array([0.,1.]))
    # Program also handles rank deficiency and binding constraints.
    near('active_guard',solve(np.eye(2),[1.,0.],[1.,-1.]),np.array([.5,.5]))
    near('tied_solution',solve(np.ones((2,2)),[1.,1.],[0.,0.]),np.array([.5,.5]))
    near('empty_signal',solve(np.zeros((2,2)),[0.,0.],[0.,0.]),np.zeros(2))
    near('no_feasible_gain',solve(np.eye(2),[1.,1.],[.03,.4]),np.zeros(2))
    return dict(scope='Algebra only. Not a data or model result.',blocks=8,angle_settings=5,
                max_scaled_errors=err,
                credited_scores=dict(initial=float(first[0][0]),bias_only=float(bias[0][0]),
                                     wider_separation=float(sep[0][0])))


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
