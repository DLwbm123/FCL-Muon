"""Paired frozen forward passes. The oracle is computed only after the two states."""
import csv
import os
import time
import torch
import worker as prior
from torch.nn.functional import linear
from research.stat_ablation.oat_oracle import dense_stats
from coordinates import fixed_features, increment, append, project
from limits import ROOT, guard

PLAN = [('ir', b, s, a) for s in range(3)
        for b, a in [('pca','adamw'), ('rrs','equal')]]
TAGS = ('R','F','Full','F57','rd','fd','J')
FIELDS = (*prior.FIELDS, 'new_within_hits')
NAMES = ('basis','seed','arm')


def output(stem, i, rows):
    f = ROOT / f'{stem}_{i}.csv'
    tmp = f.with_suffix('.part')
    with tmp.open('w',newline='') as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(f)


def key_for(row):
    return ('ir',row['basis'],int(row['seed']),row['arm'])


def references():
    with (ROOT/'anchors.csv').open() as f:
        refs={(key_for(r),int(r['stage']),r['cell']):r for r in csv.DictReader(f)
              if r['condition']=='default' and key_for(r) in PLAN and r['cell'] in ('actual','joint')}
    assert len(refs)==120
    return refs


def exact(items, offset, nc):
    x, y = [torch.cat(v) for v in zip(*items,strict=True)]
    return dense_stats(x,y-offset,nc)


def validate_groups(p, items, t):
    partitions = p.manifest['partitions']['train'][t-1]
    assert len(partitions)==len(items)==10
    for (x,y), ids in zip(items,partitions,strict=True):
        assert len(ids)==len(x)>0 and torch.isfinite(x).all()
        assert torch.equal(y,torch.tensor([p.manifest['labels']['train'][u] for u in ids]))


def metrics(mean, scatter, dense, coded):
    def error(m,s):
        assert len(m)==len(mean)
        return (float((mean-m).square().sum()/len(m)),
                float((scatter-s).norm()/s.norm()))
    me,se = error(dense['means'],dense['scatter'])
    ma,sa = error(coded['means'],coded['scatter'])
    return dict(mu_mse=me,scatter_rel=se,mu_mse64=ma,scatter_rel64=sa)


def audit(key, refs, stage, models, test, ntrain, dense, coded):
    z, y = test
    x = z.float().cuda()
    cut = (stage-1)*20
    rows = []
    for tag in TAGS:
        means, S, old_S = models[tag]
        assert len(means)==cut+20
        _, w, b = prior.lda(means, S, ntrain)
        scores = linear(x,w.float().cuda(),b.float().cuda()).cpu()
        assert torch.isfinite(scores).all()
        if tag=='R':
            matched = scores.argmax(1)==y
        counts = prior.count(scores,y,cut,matched)
        if tag in ('R','J'):
            cell = 'actual' if tag=='R' else 'joint'
            prior.compare(counts,refs[key,stage,cell],FIELDS,(key,stage,tag))
        if rows:
            for k in ('old','new'):
                assert counts[k+'_hits']-rows[0][k+'_hits']==counts[k+'_gain']-counts[k+'_loss']
        errs = metrics(means[:cut],old_S,dense,coded)
        rows.append(dict(zip(NAMES,key[1:]),stage=stage,method=tag,**counts,**errs))
    return rows


def initial(key, first, refs):
    first = dict(first,new_within_hits=first['hits'],old_gain=0,old_loss=0,new_gain=0,new_loss=0)
    for c in ('actual','joint'):
        prior.compare(first,refs[key,1,c],FIELDS,(key,1,c))
    return [dict(zip(NAMES,key[1:]),stage=1,method=tag,
                 **{k:first[k] for k in (*FIELDS,'old_gain','old_loss','new_gain','new_loss')},
                 mu_mse='',scatter_rel='',mu_mse64='',scatter_rel64='') for tag in TAGS]


@torch.no_grad()
def replay(i, key, refs):
    clock = time.time()
    control = prior.selected(key)
    p, cpt, base, first = prior.restore(key,control)
    fixed, _, _, _ = prior.restore(key,control)
    P = prior.nested_basis()[:, :64].contiguous()
    assert torch.equal(P,p.R.cpu().double()) and cpt==20
    assert p.manifest['partitions']==fixed.manifest['partitions']
    first_group = prior.train_features(fixed,1)
    validate_groups(fixed,first_group,1)
    M = torch.zeros(768,65,dtype=torch.float64)
    state = append(None,first_group,fixed_features(first_group,first_group,P),M,0)
    counts, m1, _ = project(state,M)
    assert torch.equal(counts,base['counts'])
    first_abs = float((m1-base['means']).abs().max())
    dense_R = exact(first_group,0,cpt)['scatter']
    del first_group
    mu = base['means']
    points = initial(key,first,refs)
    fits = []
    loaded = tested = 0
    for t in range(2,11):
        guard()
        now = time.time()
        offset = (t-1)*cpt
        # Current samples only, with frozen reference, before, and after encoders.
        ref = prior.train_features(fixed,t)
        before = prior.train_features(p,t)
        payload = torch.load(prior.paths(key,t),map_location='cpu',weights_only=True)
        prior.install_factors(p.model,payload,t)
        post = prior.train_features(p,t)
        for items in (ref,before,post):
            validate_groups(p,items,t)
        h = fixed_features(ref,post,P)
        step,ridge = increment(h,before,post)
        M = M+step
        counts, fm, FS = project(state,M)
        assert torch.equal(counts,base['counts'])
        state = append(state,post,h,M,offset)
        # Identical new-class packets, independent of either history.
        packets = prior.packed(p,before,post,t)
        cur = prior.merge(packets,None,P,mode='identity')[0]
        cur_dense = exact(post,offset,cpt)['scatter']
        nxt,updated,maps = prior.actual(packets,before,post,base,mu,cpt)
        assert torch.equal(nxt['counts'],state[0])
        assert torch.equal(updated[offset:],cur['means'])
        T = maps[1][0]
        hist = nxt['scatter']-cur['scatter']
        rd = T @ dense_R @ T.T
        rd = (rd+rd.T)*.5
        dense_R = rd+cur_dense
        fmeans = torch.cat([fm,cur['means']])
        models = {'R': (updated,nxt['scatter'],hist),
                  'Full':(nxt['means'],nxt['scatter'],hist),
                  'rd':(updated,dense_R,rd)}
        for tag,old in FS.items():
            models[tag]=(fmeans,old+(cur_dense if tag=='fd' else cur['scatter']),old)
        ntrain = int(nxt['counts'].sum())
        assert ntrain == sum(len(p.ids('train',j)) for j in range(t))
        base,mu = nxt,updated
        # From here on the old images and test block are evaluator-only.
        groups = [prior.train_features(p,j) for j in range(1,t)]
        dense,coded,_ = prior.oracle(p,groups)
        assert torch.equal(counts,coded['counts'])
        models['J']=(torch.cat([coded['means'],cur['means']]),coded['scatter']+cur['scatter'],coded['scatter'])
        batch = audit(key,refs,t,models,prior.test_features(p,t),ntrain,dense,coded)
        points.extend(batch)
        fits.append(dict(zip(NAMES,key[1:]),stage=t,old_classes=offset,
                         train_current=int(cur['counts'].sum()),train_old=int(counts.sum()),
                         ridge=ridge,step_norm=float(step.norm()),map_norm=float(M.norm())))
        loaded += ntrain + int(cur['counts'].sum())
        tested += batch[0]['samples']
        for adapter in p.model.adapters.values():
            adapter.merge()
        del models,groups,dense,coded,ref,before,post
        output('points',i,points)
        output('fits',i,fits)
        print('stage',i,t,round(time.time()-now,1),guard(),int(time.time()))
    assert p.accesses==dict(train_loaded=loaded,test_loaded=tested),p.accesses
    assert fixed.accesses==dict(train_loaded=24000,test_loaded=0),fixed.accesses
    final = torch.load(prior.paths(key,10).with_name('latest.pt'),map_location='cpu',weights_only=False,mmap=True)
    assert final['state']['merges']==list(range(10))
    delta = max(float((a.base.weight.cpu()-final['model'][f'backbone.blocks.{j}.attn.qkv.base.weight']).abs().max())
                for j,a in p.model.adapters.items())
    assert delta==0. and len(points)==70 and len(fits)==9
    output('verified',i,[dict(zip(NAMES,key[1:]),stages=10,checked_R=10,checked_J=10,
             t1_mean_abs=first_abs,terminal_abs=delta,**p.accesses,reference_loaded=24000,
             peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1),seconds=round(time.time()-clock,1))])
    print('done',i,guard(),int(time.time()))


if __name__=='__main__':
    assert __debug__ and torch.cuda.device_count()==1
    uid = os.environ['CUDA_VISIBLE_DEVICES']
    assert uid.startswith('GPU-') and str(torch.cuda.get_device_properties(0).uuid).lower().replace('gpu-','')==uid[4:].lower()
    prior.setup()
    refs = references()
    for key in PLAN:
        prior.check_source(key,prior.selected(key))
    print('verified',len(PLAN),guard(),int(time.time()))
    prior.Indexed.__getitem__ = prior.lookup
    for i,key in enumerate(PLAN):
        if not (ROOT/f'verified_{i}.csv').exists():
            torch.cuda.reset_peak_memory_stats()
            print('begin',i,guard(),int(time.time()))
            replay(i,key,refs)
            torch.cuda.empty_cache()
    print('complete',guard(),int(time.time()))
