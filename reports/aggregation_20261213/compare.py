"""Five aggregators from one shared batch. No held-out input enters solve()."""
import numpy as np
from aggregate import aggregate, compact, complement, distortion, product

ARMS = ('fedavg', 'regression', 'mean', 'joint', 'shuffled')


def average(p, matrices):
    return np.einsum('i,ijk->jk', p, matrices)


def regression(p, d, c):
    avg, mean = average(p, d), average(p, c)
    vals, v = np.linalg.eigh(mean)
    keep = vals > len(mean)*np.finfo(float).eps*max(0., vals.max())
    assert keep.any() and vals.min() >= -1.e-9*vals.max()
    basis = v[:, keep]
    target = average(p, product(d-avg, c))
    step = product(product(target,basis)/vals[keep],basis.T)
    err = np.linalg.norm(product(step,mean)-target)/max(np.linalg.norm(target),1e-30)
    if not np.isfinite(step).all() or err>1e-6:
        raise ArithmeticError('Least squares residual',err)
    return avg+step, int(keep.sum()), float(err), float(vals.max()/vals[keep].min())


def geometry(x, ref, h):
    g = product(ref.T,ref)
    gram = np.linalg.norm(product(x.T,x)-g)/max(np.linalg.norm(g),1e-30)
    cross = np.linalg.norm(product(h.T,x-ref))/max(np.linalg.norm(ref),1e-30)
    return gram,cross


def errors(inputs, ys):
    return sum(distortion(d,c,y) for (d,c,h),y in zip(inputs,ys,strict=True))


def solve(blocks, weights, fed, guard):
    p = weights
    assert len(blocks)==len(fed)==24 and len(p)==10 and min(p)>0
    assert np.isclose(p.sum(),1.)
    avgs = [average(p,d) for d,c,h in blocks]
    diff = max(np.max(np.abs(a-b)) for a,b in zip(avgs,fed,strict=True))
    assert diff<1e-6
    results = dict(fedavg=fed)
    rows = {}
    normal = [regression(p,d,c) for d,c,h in blocks]
    results['regression'] = np.stack([x[0] for x in normal]).astype('f').astype(float)
    orth = [compact(h)[0] for d,c,h in blocks]
    for arm in ARMS:
        guard()
        constrained = arm in ('mean','joint','shuffled')
        scale = 0.
        if constrained:
            self_metric = [(d,np.roll(c,-1,axis=0),h) for d,c,h in blocks] if arm=='shuffled' else blocks
            proposed, status = aggregate(self_metric,p,mean_only=(arm=='mean'),fp32=True)
            assert status['same_dim_sufficient']
            out = np.stack(proposed) if status['status']=='selected' else fed
            scale = max(1e-30,float(p@errors(self_metric,fed)))
            improvement = errors(self_metric,fed)-errors(self_metric,out)
            minimum = p@improvement if arm=='mean' else improvement.min()
            if status['status']=='selected' and minimum<=1e-10*scale:
                out = fed
                status['status']='deployment_gain'
            results[arm] = out
        else:
            status = dict(status='reference' if arm=='fedavg' else 'least_squares')
        x = results[arm]
        assert x.shape==(24,768,32) and np.isfinite(x).all()
        gram,cross = np.max([geometry(y,a,h) for y,a,h in zip(x,fed,orth,strict=True)],axis=0)
        if constrained and max(gram,cross)>1e-5:
            results[arm] = x = fed
            status['status']='deployment_constraint'
            gram = cross = 0.
        if arm=='regression':
            assert p@errors(blocks,x) <= p@errors(blocks,fed)+1e-8*max(p@errors(blocks,fed),1e-20)
        rows[arm] = dict(status=status['status'], fallback=int(constrained and status['status']!='selected'),
            exact_mean_max_abs=diff, gram_rel=gram, cross_rel=cross,
            step_ratio=np.linalg.norm(x)/np.linalg.norm(fed),
            shift_ratio=np.linalg.norm(x-fed)/np.linalg.norm(fed),
            min_rank=min(z[1] for z in normal) if arm=='regression' else None,
            max_condition=max(z[3] for z in normal) if arm=='regression' else None,
            max_residual=max(z[2] for z in normal) if arm=='regression' else None,
            fit_scale=scale if constrained else None,
            upper=status.get('upper'), gap=status.get('gap_over_baseline'),
            candidate_min=status.get('min_gain'), candidate_mean=status.get('avg_gain'),
            dual=status.get('dual',[None]*len(p)))
    return results, rows


def assess(blocks, p, candidates):
    """All arms scored on the TRUE pairing, including the cyclic shift control."""
    err = {k: np.zeros(len(p)) for k in ARMS}
    analytic = np.zeros(len(p))
    terms = {k:np.zeros(2) for k in ARMS}
    upper = total = 0.
    for i,(d,c,memory) in enumerate(blocks):
        avg,mean = average(p,d),average(p,c)
        analytic += distortion(d,c,avg)
        cov = average(p,product(d-avg,c-mean))
        h = compact(memory)[0]
        free = complement(h,cov)
        vals,v = np.linalg.eigh(mean)
        keep = vals>max(0.,vals.max())*len(mean)*np.finfo(float).eps
        assert keep.any() and vals.min()>=-1e-9*vals.max()
        for mat, projected in ((cov,False),(free,True)):
            energy = np.sum(product(mat,v[:,keep])**2/vals[keep])
            if projected:
                upper += energy
            else:
                total += energy
        for arm in ARMS:
            y = candidates[arm][i]
            err[arm] += distortion(d,c,y)
            delta = y-avg
            terms[arm] += [2.*np.sum(delta*cov),np.sum(delta*product(delta,mean))]
    assert upper<=total+1e-9*max(1.,total)
    result = {}
    for arm in ARMS:
        assert np.isfinite(err[arm]).all() and err[arm].min()>=-1.e-12
        gain = err['fedavg']-err[arm]
        signal,cost = terms[arm]
        residual = abs(float(p@(analytic-err[arm]))-signal+cost)
        assert residual <= 1e-8*max(float(p@analytic),1e-12)
        result[arm] = dict(weighted=float(p@err[arm]),minimum_gain=float(gain.min()),
            gain=float(p@gain),signal=signal,cost=cost,unrestricted_upper=total,
            projected_upper=upper,identity_residual=residual,fp64_base=float(p@analytic))
    return err,result
