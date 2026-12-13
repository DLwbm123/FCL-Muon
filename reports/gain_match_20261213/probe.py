"""Read-only intervention at an archived one-round endpoint, with two readouts."""
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as fn

import evaluate as base
from evaluate import replay, guard, ROOT, install, export, log, read
from research.stat_ablation.oat import lda
from rules import HEADS, BASE, initial, nearest, midpoint

PRIOR = Path(os.environ['PRIOR']).resolve()
assert Path(base.__file__).resolve().parent == PRIOR and PRIOR != ROOT
REF = {'start':'start', 'F1':'F_low', 'Fs':'F_high', 'W':'W_high'}
SPLITS = ('q','v','old','new')


def construct(p, key, history, support, weights):
    """No scores enter the solve. Shuffle normalized moments, never masses."""
    packets = p.packets.copy()
    prior, checks, local = base.rebuild(p,key,history,support,weights)
    p.packets = packets
    blocks = base.previous.blocks_for(p,history,local)
    assert not p.packets
    rotated = [base.regression(weights,d,np.roll(c,-1,axis=0)) for d,c,_ in blocks]
    other = np.stack([x[0] for x in rotated])
    f, w = prior['F_low'], prior['W_high']
    size = np.linalg.norm(f)
    along = lambda x: float(np.sum(x*f)/(size*size))
    s, a = float(np.linalg.norm(w)/size), along(w)
    u, v = w-a*f, other-along(other)*f
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    assert min(nu,nv)>1e-10*size
    assert max(abs(along(u)),abs(along(v)))<1e-10
    grid = initial(s)
    cells = dict(start=prior['start'], W=w, proj=a*f, flip=a*f-u, shuffle=a*f+(nu/nv)*v)
    cells.update({name:x*f for name,x in grid.items()})
    params = dict(s=s, a=a, ortho_ratio=nu/size, shuffle_raw_ortho=nv/size,
                  shuffle_cos=float(np.sum(u*v)/(nu*nv)),
                  shuffle_min_rank=min(x[1] for x in rotated),
                  solve_residual=checks['W_high']['least_squares_error'],
                  shuffle_residual=max(x[2] for x in rotated),
                  scale_error=checks['W_high']['ref_scale_error'])
    basis = np.repeat(np.stack([a.A.detach().cpu().double().numpy()
                               for a in p.model.adapters.values()]),2,axis=0)
    gram = basis @ basis.transpose(0,2,1)
    def physical(x):
        return float(np.sqrt(np.sum((x@gram)*x)))
    def deploy(name):
        x = np.asarray(cells[name],dtype=np.float32).astype(float)
        assert np.isfinite(x).all()
        if name in REF:
            assert np.array_equal(x,prior[REF[name]])
        cells[name] = x
        special = name in ('W','flip','shuffle')
        target_a = grid[name] if name in grid else (0 if name=='start' else a)
        expected = w if special else target_a*f
        target_perp = nu if special else 0.
        actual, par = np.linalg.norm(x), along(x)
        perp = np.linalg.norm(x-par*f)
        ba = physical(x)
        error = max(abs(actual-np.linalg.norm(expected))/size,
                    abs(ba-physical(expected))/physical(f),
                    abs(par-target_a),abs(perp-target_perp)/size)
        assert error<=1.e-5,(name,error)
        residual_cos = float(np.sum((x-par*f)*u)/(perp*nu)) if special else None
        if special:
            target_cos = {'W':1., 'flip':-1., 'shuffle':params['shuffle_cos']}[name]
            assert abs(residual_cos-target_cos)<=1.e-5
        return dict(**params, norm_B=actual, norm_BA=ba, projection=par, orthogonal=perp/size,
                    cosine_U=residual_cos, max_deploy_error=error)
    return cells,grid,local,deploy


def prepare(p, groups):
    cache = []
    for ids in groups:
        batches, labels = [], []
        for x,y in p.loader(p.raw[0],ids,p.cfg['batch']):
            p.budget()
            batches.append(p.test_tf(x.to(p.device)))
            labels.append(y)
        y = torch.cat(labels)
        assert y.tolist()==[p.manifest['labels']['train'][i] for i in ids]
        cache.append((batches,y))
    return cache


def embed(p, unit):
    batches,y = unit
    features = []
    for x in batches:
        p.budget()
        z = p.model.backbone.forward_features(x)[:,0]
        features.append(fn.normalize(z,dim=1))
    return torch.cat(features),y.to(p.device)


def subset(samples, indices):
    return [(z[i],y[i]) for (z,y),i in zip(samples,indices,strict=True)]


def head_from_pairs(p,t,prev,means,pre,post):
    """Archived OAT64 means and Full rank64 scatter. No changes to prior state."""
    packets = replay.packed(p,pre,post,t)
    state, centers = replay.advance(packets,pre,post,prev,means,20)
    n0 = int(prev['counts'].sum())
    z,y = [torch.cat(g) for g in zip(*post,strict=True)]
    ids = y-20*(t-1)
    n = torch.bincount(ids,minlength=20)
    assert len(n)==20 and min(n)>0 and torch.equal(n.double(),state['counts'][-20:])
    assert int(state['counts'].sum())==n0+len(y)
    exact = torch.zeros((20,768),dtype=torch.double).index_add_(0,ids,z.double()) / n[:,None]
    mu_error = (centers[-20:]-exact).abs().max().item()
    assert mu_error<=1e-6 and torch.equal(centers[-20:],state['means'][-20:])
    center_shift = float((centers[:-20]-means).norm(dim=1).mean())
    if pre is post:
        assert center_shift<1e-10
    _,w,b = lda(centers,state['scatter'],state['counts'].sum())
    assert torch.isfinite(w).all() and torch.isfinite(b).all()
    return (None,w.to(p.device),b.to(p.device)),(len(y),int(n.min()),mu_error,center_shift)


def score(head, features, group):
    _,w,b = head
    cut = len(w)-20
    z,y = features
    old = group=='old'
    assert y.min()>=0 and y.max()<len(w) and bool(((y<cut)==old).all())
    s = fn.linear(z.double(),w,b)
    pred = s.argmax(1)
    own,other,ids = (s[:,:cut],s[:,cut:],y) if old else (s[:,cut:],s[:,:cut],y-cut)
    h = pred==y
    inside = own.argmax(1)==ids
    cross = pred>=cut if old else pred<cut
    assert (h<=inside).all() and ((inside & ~h)<=cross).all()
    gap = torch.logsumexp(other,1)-s.gather(1,y[:,None]).squeeze(1)
    loss = torch.logaddexp(gap,torch.zeros_like(gap))
    assert torch.isfinite(loss).all() and torch.isfinite(s).all()
    return (dict(n=len(y),hits=int(h.sum()),within=int(inside.sum()),cross=int(cross.sum()),
                 stolen=int((inside & ~h).sum()),loss=float(loss.mean())),h.cpu().numpy())


def positions(support, fit, query):
    ix_p, ix_q = [],[]
    for ordered,p,q in zip(support,fit,query,strict=True):
        lookup = {v:j for j,v in enumerate(ordered)}
        assert len(ordered)==len(lookup)==len(p)+len(q)
        assert set(p).isdisjoint(q) and set(p).union(q)==set(ordered)
        ix_p.append(torch.tensor([lookup[v] for v in p]))
        ix_q.append(torch.tensor([lookup[v] for v in q]))
    return ix_p,ix_q


def calibrate(p,key,t,prev,means,fixed,support,fit,query,cells,grid,deploy):
    """The only model-selection inputs are training-side observations."""
    cache = prepare(p,support)
    pi, qi = positions(support,fit,query)
    heads, checks, results = {},{},{}
    hits = {h:{} for h in HEADS}
    arms = list(BASE)
    for arm in arms:
        guard()
        checks[arm] = deploy(arm)
        install(p,cells[arm])
        post = [(z.cpu(),y.cpu()) for z,y in (embed(p,unit) for unit in cache)]
        sub = subset(post,pi)
        if arm=='start':
            pre, sub_pre = post, sub
        calib,diag_p = head_from_pairs(p,t,prev,means,sub_pre,sub)
        final,diag_s = head_from_pairs(p,t,prev,means,pre,post)
        checks[arm].update(fit_n=diag_p[0],fit_min=diag_p[1],fit_error=diag_p[2],
                           fit_shift=diag_p[3],support_n=diag_s[0],support_min=diag_s[1],
                           support_error=diag_s[2],support_shift=diag_s[3])
        heads[arm] = dict(frozen=fixed,rebuilt=final)
        for k,(z,y) in enumerate(subset(post,qi)):
            part = z.to(p.device),y.to(p.device)
            results['rebuilt',arm,'q',k] = score(calib,part,'q')
            results['frozen',arm,'q',k] = score(fixed,part,'q')
        for h in HEADS:
            hits[h][arm] = sum(results[h,arm,'q',k][0]['hits'] for k in range(10))
        log('calibrate',key,arm,hits['rebuilt'][arm],hits['frozen'][arm])
        # The list extends only after all fixed candidates have been recorded.
        if arm==arms[-1]:
            mid = midpoint(grid,hits['rebuilt'])
            if mid is not None:
                name = 'mid'+str(1+len(arms)-len(BASE))
                grid[name] = mid
                cells[name] = mid*cells['F1']
                arms.append(name)
    selected = {h:nearest(grid,hits[h]) for h in HEADS}
    return arms,heads,checks,results,hits,selected


def audit_reference(key, results):
    archived = {(r['arm'],int(r['slot'])):r for r in read(PRIOR/f'clients_{key}.csv')}
    source = base.prior_rows(key)
    worst = 0.
    for k in range(10):
        for arm,tag in REF.items():
            previous = archived[tag,k]
            for g in ('v','old','new'):
                r = results['frozen',arm,g,k][0]
                for col in ('n','hits','within','cross','stolen'):
                    assert r[col]==int(previous[g+'_'+col]),(key,arm,g,k,col)
                worst = max(worst,abs(r['loss']-float(previous[g+'_loss'])))
        worst = max(worst,base.verify(results['frozen','local','v',k][0],source['local',k]))
    assert worst<=1.e-7
    return archived,worst


def records(seed,t,arms,grid,selected,results,archived,fit,query,weights):
    def pair(h,a,g,k):
        now = results[h,a,g,k]
        reference = results[h,selected[h],g,k]
        current = base.paired(now,results[h,'start',g,k],results[h,'F1',g,k])
        for tag,arm in [('match',selected[h]),('W','W')]:
            ref = results[h,arm,g,k][1]
            current[tag+'_lost'] = int((ref & ~now[1]).sum())
            current[tag+'_gained'] = int((~ref & now[1]).sum())
            assert current[tag+'_gained']-current[tag+'_lost']==current['hits']-int(ref.sum())
        assert current['n']==len(reference[1])
        return {g+'_'+name:value for name,value in current.items()}
    for h in HEADS:
        for arm in arms:
            for k in range(10):
                old = archived['F_low',k]
                assert len(fit[k])==int(old['fit']) and len(query[k])==int(old['query'])
                assert abs(weights[k]-float(old['weight']))<1.e-12
                row = dict(seed=seed,stage=t,head=h,arm=arm,slot=k,scale=grid.get(arm),
                           selected=selected[h],primary=selected['rebuilt'],weight=weights[k],
                           fit=len(fit[k]),query=len(query[k]))
                for g in SPLITS:
                    row.update(pair(h,arm,g,k))
                learned_fields = dict.fromkeys(('learned','missing','rescued','extra_lost','learned_kept'))
                if h=='frozen':
                    get = lambda a:results[h,a,'v',k][1]
                    learned = ~get('start') & get('local')
                    f,hit = get('F1'),get(arm)
                    learned_fields.update(learned=int(learned.sum()),missing=int((learned & ~f).sum()),
                           rescued=int((learned & ~f & hit).sum()), extra_lost=int((learned & f & ~hit).sum()),
                           learned_kept=int((learned & hit).sum()))
                    if arm in REF:
                        for name,value in learned_fields.items():
                            assert value==int(archived[REF[arm],k][name])
                yield dict(**row,**learned_fields)


def trial(p,seed,t,prev,means,history,ref):
    assert not torch.is_grad_enabled()
    p.model.eval()
    assert all(not b.count_nonzero() for b in p.model.b_parameters())
    key = f'{seed}_{t:02d}'
    before = p.accesses['test_loaded']
    support,fit,query,val,weights = replay.groups(p,seed,t)
    fixed = replay.readout(p,fit,prev,means)
    cells,grid,local,deploy = construct(p,key,history,support,weights)
    log('geometry',key,grid['Fs'],guard())
    arms,heads,checks,results,hits,selected = calibrate(
        p,key,t,prev,means,fixed,support,fit,query,cells,grid,deploy)
    assert p.accesses['test_loaded']==before
    choice = [dict(seed=seed,stage=t,arm=a,scale=grid.get(a),q_n=sum(map(len,query)),
                   q_rebuilt=hits['rebuilt'][a],q_frozen=hits['frozen'][a],
                   selected_rebuilt=selected['rebuilt'],selected_frozen=selected['frozen'],
                   test_read_in_trial=0) for a in arms]
    output = ROOT/f'lock_{key}.csv'
    if output.exists():
        assert read(output)==[{k:('' if v is None else str(v)) for k,v in r.items()} for r in choice]
    else:
        export(output,choice)
    log('locked',key,selected,len(arms),guard())
    cache = base.data(p,t,support,val)
    assert p.accesses['test_loaded']-before==sum(base.SIZES[t])
    for arm in arms:
        guard()
        install(p,cells[arm])
        for (group,k),batch in cache.items():
            features = embed(p,batch)
            for h in HEADS:
                results[h,arm,group,k] = score(heads[arm][h],features,group)
        counts = [sum(results[h,arm,g,k][0]['hits'] for k in range(10))
                  for h in HEADS for g in ('v','old','new')]
        log('hits',key,arm,*counts)
    for k in range(10):
        install(p,local[k])
        results['frozen','local','v',k] = score(fixed,embed(p,cache['v',k]),'v')
    archived,error = audit_reference(key,results)
    clients = list(records(seed,t,arms,grid,selected,results,archived,fit,query,weights))
    assert len(clients)==20*len(arms)
    metrics = [dict(seed=seed,stage=t,arm=a,**ref,**checks[a],ref_loss_max_abs=error,
                    train_steps=0,old_test=base.SIZES[t][0],new_test=base.SIZES[t][1],
                    peak_bytes=torch.cuda.max_memory_allocated()) for a in arms]
    export(ROOT/f'check_{key}.csv',metrics)
    export(ROOT/f'clients_{key}.csv',clients)
    log('point complete',key,error,len(clients),guard())


if __name__=='__main__':
    assert __debug__ and tuple(replay.TARGETS)==(2,5,10)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7' and torch.cuda.device_count()==1
    replay.Runner = base.ReadOnly
    base.trial = trial
    locks = replay.exclusive()
    replay.setup()
    for seed in (0,1):
        base.run(seed)
        torch.cuda.empty_cache()
    log('complete',guard())
