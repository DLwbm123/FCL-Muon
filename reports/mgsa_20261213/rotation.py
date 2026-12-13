"""FP64 geometry in the original A coordinates. All installed increments are FP32."""
import numpy as np

import geometry
from criteria import CONTROLS


def dot(x,y):
    return float(np.vdot(x,y))


def energy(x,m):
    return np.sum((x@m)*x,axis=(-2,-1))


def length(x,m):
    return float(np.sqrt(np.maximum(0.,np.sum(energy(x,m)))))


def relative(a,b):
    a,b = np.asarray(a),np.asarray(b)
    if np.any((b==0)&(a!=0)):
        raise ArithmeticError('changed zero reference')
    return float(np.max(np.abs(a-b)/np.where(b==0,1.,np.abs(b))))


def ratio(a,b):
    return float(a/b) if b else None


def rotate(op,angles,other,kind):
    if kind=='paired':
        return geometry.apply(op,angles)
    f,_,_,_,blocks = op
    x,y=angles
    result=f.copy()
    for (v,t,u,phi,eta),m in zip(blocks,other,strict=True):
        theta=phi*(x*eta+y*(1-eta))
        if theta==0.:
            continue
        direction = -u if kind=='negative' else m
        if direction is None:
            return None
        result+=((np.cos(theta)-1)*t + np.sin(theta)*direction) @ v.T
    return result


class Angles:
    def __init__(self,blocks,weights,history,bases,f,w):
        assert len(blocks)==len(history)==len(bases)==len(f)==len(w)==24
        self.f,self.w=f,w
        self.c,self.h=[],np.stack(history)
        self.aat=bases@bases.transpose(0,2,1)
        self.l=np.linalg.cholesky(self.aat)
        self.a=dot(f,w)/dot(f,f)
        self.ops,self.other,self.modes=[],[],[]
        self.residual=0.
        self.diff64=0.
        self.loss_const=0.
        self.mean_dc=[]
        self.unavailable=0
        self.singular=0
        self.weight=weights
        for b,(d,c,_) in enumerate(blocks):
            op=geometry.plan(np.zeros_like(f[b]),d,c,weights,history[b],(f[b],w[b]))
            _,mean,k,v,items=op
            self.c.append(mean)
            self.ops.append(op)
            self.mean_dc.append(np.einsum('i,ijk->jk',weights,d@c))
            self.loss_const+=weights@energy(d,c)
            native=np.einsum('i,ijk->jk',weights,d)
            self.diff64=max(self.diff64,np.max(np.abs(native-f[b])))
            error=np.linalg.norm((w[b]-f[b])@mean-k)/max(1e-30,np.linalg.norm(k))
            self.residual=max(self.residual,error)
            assert error <= 1e-5
            if v is None:
                self.singular+=1
                self.other.append([])
                continue
            assert np.max(np.abs(v.T@mean@v-np.eye(32)))<1e-6
            sc=np.roll(c,-1,axis=0)
            sk=np.einsum('i,ijk->jk',weights,(d-native)@(sc-np.einsum('i,ijk->jk',weights,sc)))
            subs=[]
            for j,(g,t,u,phi,eta) in enumerate(items):
                z=(w[b]-self.a*f[b])@mean@g
                tangent=z-t*(dot(t,z)/dot(t,t))
                assert np.linalg.norm(tangent-u*(np.linalg.norm(tangent)/np.linalg.norm(u)))<1.e-9
                swap=sk@g
                r=swap-t*(dot(swap,t)/dot(t,t))
                if np.linalg.norm(r)<=1e-12*max(1.,np.linalg.norm(swap),np.linalg.norm(t)):
                    subs.append(None)
                    self.unavailable+=1
                    cos=None
                else:
                    subs.append(r*(np.linalg.norm(t)/np.linalg.norm(r)))
                    cos=dot(u,subs[-1])/dot(u,u)
                self.modes.append(dict(block=b,layer=b//2,part='QV'[b%2],index=j,dim=g.shape[1],
                        h=1/eta-1,eta=eta,phi_deg=np.degrees(phi),f2=dot(t,t),u2=dot(z,z),
                        tangent2=dot(tangent,tangent),shuffle_cos=cos))
            self.other.append(subs)
        self.c=np.stack(self.c)
        self.mean_dc=np.stack(self.mean_dc)
        self.ec=energy(f,self.c)
        self.eh=energy(f,self.h)
        self.total_u2=float(energy(w-self.a*f,self.c).sum())
        if sum(m['dim'] for m in self.modes)==768:
            assert relative(sum(m['u2'] for m in self.modes),self.total_u2)<1e-6
        self.tangent2=sum(m['tangent2'] for m in self.modes)
        self.cost_f=self.cost(f)
        self.cells={}
        self.info={}

    def cost(self,x):
        return self.loss_const-2*dot(self.mean_dc,x)+float(energy(x,self.c).sum())

    def deploy(self,name,angles=None):
        kind='mixed'
        if name=='W':
            candidate=self.w
        elif name=='proj':
            candidate=self.f*self.a
        else:
            assert len(angles)==2 and all(0.<=v<=1. for v in angles)
            kind='swap' if name.startswith('shuffle') else (
                    'negative' if name in ('flip','reverse_arc') else 'paired')
            parts=[rotate(op,angles,m,kind) for op,m in zip(self.ops,self.other,strict=True)]
            if any(z is None for z in parts):
                raise ArithmeticError('Incomparable shuffled direction at a nonzero angle')
            candidate=np.stack(parts)
        x=np.asarray(candidate,dtype=np.float32).astype(float)
        assert np.isfinite(x).all()
        if name=='F':
            assert np.array_equal(x,self.f)
        same=next((a for a,y in self.cells.items() if np.array_equal(x,y)),None)
        self.cells[name]=self.cells[same] if same else x
        ec,eh=energy(x,self.c),energy(x,self.h)
        errors=[relative(ec,self.ec),relative(eh,self.eh)]
        if kind!='mixed':
            assert max(errors)<=1e-5,(name,errors)
        dist=x-self.f
        dc,dh=length(dist,self.c),length(dist,self.h)
        matched_c=matched_h=None
        if name in CONTROLS:
            other=self.cells[CONTROLS[name]]-self.f
            matched_c=abs(dc-length(other,self.c))/length(self.f,self.c)
            matched_h=abs(dh-length(other,self.h))/length(self.f,self.h)
            assert max(matched_c,matched_h)<=1e-5
        rot=[]
        if angles is not None:
            a,b=angles
            rot=[m['phi_deg']*(a*m['eta']+b*(1-m['eta'])) for m in self.modes]
        change=self.cost_f-self.cost(x)
        if kind=='paired':
            assert change>=-1e-7*self.cost_f
        # The nonzero singular values of X A equal those of X chol(A A^T).
        low=x@self.l
        sv=float(np.sqrt(np.linalg.eigvalsh(low.transpose(0,2,1)@low).max()))
        self.info[name]=dict(direction=kind,reuse=same,
                angle_mean_deg=np.mean(rot) if rot else None,
                angle_med_deg=np.median(rot) if rot else None,
                angle_max_deg=max(rot,default=None),norm_B=np.linalg.norm(x),
                norm_BA=length(x,self.aat),sv_max_BA=sv,
                delta_BA=length(dist,self.aat),ec=ec.sum(),eh=eh.sum(),
                max_ec_error=errors[0],max_eh_error=errors[1],match_c=matched_c,match_h=matched_h,
                dc_ratio=ratio(dc,length(self.f,self.c)),dh_ratio=ratio(dh,length(self.f,self.h)),
                regression_loss=self.cost(x),regression_gain=change)
        return same

    def summary(self):
        cur,hist=[self.cells[a]-self.f for a in ('current','history')]
        resp=ratio(dot(cur@self.c,hist),length(cur,self.c)*length(hist,self.c))
        return dict(active=sum(m['dim'] for m in self.modes),singular_blocks=self.singular,
            degenerate_shuffle=self.unavailable,tangent2=self.tangent2,u2=self.total_u2,
            tangent_share=ratio(self.tangent2,self.total_u2),projection=self.a,
            regression_formula_rel=self.residual,fp32_anchor_abs=self.diff64,
            probe_cos_C=resp,probe_cos_B=ratio(dot(cur,hist),np.linalg.norm(cur)*np.linalg.norm(hist)))
