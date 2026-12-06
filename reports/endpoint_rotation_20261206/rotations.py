"""Fit a random control to two observed response changes without access to history."""
import torch


def energy(k, metric):
    return (k * metric.T).sum()


def response(rotation, ks, c):
    diff = rotation - torch.eye(len(c), dtype=c.dtype)
    return torch.stack([(energy(diff.T @ k @ diff,c)/energy(k,c)).clamp_min(0).sqrt() for k in ks])


def random_control(ks, c, target, angle, seed):
    gen = torch.Generator().manual_seed(seed)
    identity = torch.eye(len(c),dtype=c.dtype)
    if target.max() == 0:
        return identity
    for _ in range(4):
        x = torch.randn(c.shape,generator=gen,dtype=c.dtype)
        x = (x-x.T)/2
        x *= angle/torch.linalg.matrix_norm(x,2)
        def residual(v):
            rot = torch.matrix_exp((v-v.T)/2)
            return response(rot,ks,c)/target-1
        for _ in range(35):
            err = residual(x)
            if float(err.abs().max()) < 1e-6:
                return torch.matrix_exp((x-x.T)/2)
            jac = torch.autograd.functional.jacobian(residual,x).reshape(2,-1)
            step = (jac.T @ torch.linalg.solve(jac@jac.T+1e-12*torch.eye(2,dtype=c.dtype),err)).reshape_as(x)
            for scale in (1.,.5,.25,.125,.0625):
                trial=x-scale*step
                if residual(trial).norm()<err.norm():
                    x=trial
                    break
            else:
                break
    raise ValueError("Could not match both branch responses")


def operators(layer, stats, seed):
    a,bq,bv = [x.double() for x in layer]
    h,c,gap = stats
    h,c = (h+h.T)/2,(c+c.T)/2
    ks=[b.T@b for b in (bq,bv)]
    k=sum(ks)
    omega=h@k-k@h
    identity=torch.eye(len(k),dtype=k.dtype)
    base=energy(k,h)
    angle=0.
    guided=identity
    norm=torch.linalg.matrix_norm(omega,2)
    if norm>1e-14*h.norm()*k.norm():
        for i in range(21):
            candidate_angle=.2/(2**i)
            candidate=torch.matrix_exp((candidate_angle/norm)*omega)
            if response(candidate,ks,c).max()<=.1 and energy(candidate.T@k@candidate,h)<base:
                guided,angle=candidate,candidate_angle
                break
    target=response(guided,ks,c)
    random=random_control(ks,c,target,angle,seed)
    record=dict(rrs_gap=gap,commutator_ratio=float(omega.norm()/(h.norm()*k.norm())),angle=angle,base=float(base))
    for name,r in [('guided',guided),('random',random)]:
        used=[]
        spectral=[]
        post_energy=0.
        for b,kb in zip((bq,bv),ks,strict=True):
            changed=(b@r).float().double()
            diff=changed-b
            used.append(float((energy(diff.T@diff,c)/energy(kb,c)).sqrt()))
            post_energy+=float(energy(changed.T@changed,h))
            # Singular values of BA from its 32-dimensional left factorization.
            right=torch.linalg.cholesky(a@a.T)
            s=torch.linalg.svdvals(b@right)
            spectral.append(float((torch.linalg.svdvals(changed@right)-s).abs().max()/s[0]))
        record.update({name+'_q':used[0],name+'_v':used[1],name+'_energy':post_energy,
                       name+'_spectrum_error':max(spectral)})
        assert max(used)<.100001 and max(spectral)<1e-5,record
    for key in ('q','v'):
        assert abs(record['random_'+key]-record['guided_'+key])<=max(1e-6,.01*record['guided_'+key])
    return guided,random,record
