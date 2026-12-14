"""One server round, using the regression solver from the frozen one-round test."""
import numpy as np
from compare import regression


def energy(z, c):
    return float(np.sum((z @ c)*z))


def fuse(origin, endpoints, avg32, sizes, current, history, basis):
    n = np.asarray(sizes,dtype=float)
    assert n.shape==(10,) and n.min()>0 and endpoints.shape==(10,24,768,32)
    p = n/n.sum()
    start = origin.astype(float)
    d = endpoints.astype(float)-start
    f = avg32.astype(float)-start
    assert np.isfinite(d).all() and np.isfinite(f).all()
    fm = np.einsum('i,ijkl->jkl',p,d)
    diff = np.max(np.abs(fm-f))
    if diff>1e-6*max(1., np.max(np.abs(start))):
        raise ArithmeticError('reference mean differs')
    assert current.shape == (12,10,32,32) and history.shape==(12,32,32)
    rows, deployed = [], []
    for j,x in enumerate(np.moveaxis(d,1,0)):
        c, h, a = current[j//2],history[j//2],basis[j//2]
        w, rank, err, condition = regression(p,x,c)
        # Round just once, on the endpoint B, not on its increment.
        new = (start[j]+w).astype(np.float32)
        actual = new.astype(float)-start[j]
        if not np.isfinite(actual).all():
            raise ArithmeticError('nonfinite output')
        mean = np.einsum('k,kij->ij',p,c)
        def loss(z):
            delta = z[None]-x
            return float(np.sum(np.sum((delta @ c)*delta,axis=(1,2))*p))
        lf, lw = loss(f[j]), loss(actual)
        expected = energy(w-f[j],mean)-energy(w-actual,mean)
        check = abs(lf-lw-expected)/max(lf,1e-20)
        if err>1e-6 or lw>lf+1e-6*max(lf,1e-20) or check>1e-6:
            raise ArithmeticError(('regression normal equations', j, lf,lw,err,check))
        row = dict(block=j,rank=rank,condition=condition,residual=err,
                   identity_error=check,loss_F=lf,loss_W=lw)
        for label,z in [('F',f[j]),('W',actual),('R',actual-f[j])]:
            row['step2_'+label] = energy(z,a@a.T)
            row['current_'+label] = energy(z,mean)
            row['history_'+label] = energy(z,h)
            row['peak_'+label] = float(np.linalg.svd(z,compute_uv=False)[0])
        rows.append(row)
        deployed.append(new)
    metrics = {k:float(sum(r[k] for r in rows)) for k in rows[0]
               if k.startswith(('step2_', 'current_', 'history_', 'loss_'))}
    for label in ('F','W','R'):
        metrics['step_'+label] = metrics.pop('step2_'+label)**.5
    for field in ('condition','residual','identity_error','peak_F','peak_W','peak_R'):
        metrics['max_'+field]=float(max(r[field] for r in rows))
    metrics.update(min_rank=int(min(r['rank'] for r in rows)),mean_error=float(diff))
    assert np.isfinite(list(metrics.values())).all()
    return np.stack(deployed), metrics,rows


def check():
    # Weighted full-rank normal equations and the constant-data limit.
    rng=np.random.default_rng(7268)
    x=rng.normal(size=(10,12,5))
    a=rng.normal(size=(10,5,5))
    c=a@a.transpose(0,2,1)
    p=np.arange(1,11)/55
    avg=np.einsum('i,ijk->jk',p,x)
    m=np.einsum('i,ijk->jk',p,c)
    target=np.einsum('i,ijk->jk',p,x@c)
    w,rank,_,_=regression(p,x,c)
    assert rank==5 and np.allclose(w,np.linalg.solve(m,target.T).T,atol=1e-10,rtol=1e-10)
    c=np.repeat(c[:1],10,axis=0)
    assert np.allclose(regression(p,x,c)[0],avg,atol=1e-10,rtol=1e-10)
    c[:,4,:]=0
    c[:,:,4]=0
    w,rank,_,_=regression(p,x,c)
    assert rank==4 and np.allclose(w[:,4],avg[:,4])
