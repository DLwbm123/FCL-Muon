"""Read-only scoring after all arms at a point have been locked."""
import math
import torch
from torch.nn import functional as F
import worker
from engine import read, dump, log
from controlled import ARMS
from limits import ROOT,guard
from research.head_regmean.pilot import observe
from research.stat_ablation.oat import lda
from research.stat_ablation.oat_oracle import features, test_features
from research.stat_ablation.oat_replay import packed


def enable_lossless_cache(p):
    # The archived worker round-trips every first input exactly to uint8 on
    # CPU and checks labels. No on-disk cache, no change to loader or RNG.
    worker.attach(p.raw)
    worker.Indexed.__getitem__ = worker.lookup


def score(pair,w,b,cut):
    z,y = pair
    logits = F.linear(z.float().cuda(),w.float().cuda(),b.float().cuda()).cpu()
    assert torch.isfinite(logits).all() and logits.shape==(len(y),cut+20)
    pred = logits.argmax(1)
    old = y<cut
    in_old = logits[:,:cut].argmax(1)
    in_new = logits[:,cut:].argmax(1)+cut
    hit = pred==y
    within = torch.where(old,in_old,in_new)==y
    crossing = (pred<cut)!=old
    assert (within>=hit).all() and (crossing>=(within & ~hit)).all()
    return torch.stack([y,hit,within,crossing],1)


def counts(x,ref):
    assert torch.equal(x[:,0],ref[:,0])
    h,w,c = x[:,1:].bool().T
    a,d,_ = ref[:,1:].bool().T
    return dict(n=len(h),hits=int(h.sum()),within=int(w.sum()),
                stolen=int((w & ~h).sum()),cross=int(c.sum()),
                won=int((h & ~a).sum()),lost=int((a & ~h).sum()),
                within_won=int((w & ~d).sum()),within_lost=int((d & ~w).sum()))


def geometry(snap,ref):
    a = snap['A'].double().repeat_interleave(2,dim=0)
    G = a @ a.mT
    u = snap['B'].double()
    v = ref['B'].double()
    dot = lambda x,y: float(((x @ G)*y).sum())
    len1 = math.sqrt(dot(u,u))
    len0 = math.sqrt(dot(v,v))
    cosine = dot(u,v)/(len1*len0)
    return dict(aggregate_F=len1,relative_change=math.sqrt(dot(u-v,u-v))/len0,
                aggregate_angle_deg=math.degrees(math.acos(min(1.,max(-1.,cosine)))))


@torch.no_grad()
def evaluate(p,seed,t,s,v,state,mu,recover):
    path = ROOT/f'scores_{seed}_{t}.csv'
    by_client = ROOT/f'val_{seed}_{t}.csv'
    if path.exists():
        assert len(read(path))==len(ARMS) and len(read(by_client))==10*len(ARMS)
        return
    model = p.model
    assert all(not b.count_nonzero() for b in model.b_parameters())
    checkpoint = {m:recover(seed,t,m) for m in ARMS}
    ref = checkpoint['E']
    for snap in checkpoint.values():
        for field in ('head','A','cuda','cpu','sizes'):
            assert torch.equal(snap[field],ref[field])
    assert torch.equal(torch.stack([a.A for a in model.adapters.values()]).cpu(),ref['A'])
    assert torch.equal(model.rows[-1].detach().cpu(),ref['head'])
    assert ref['sizes'].tolist()==list(map(len,s))
    cuts = (t-1)*20
    rows,clients = [],[]
    ntest = sum(len(p.ids('test',i)) for i in range(t))
    test_before = p.accesses['test_loaded']
    with observe(model):
        pre = [features(p,0,ids) for ids in s]
        for arm in ARMS:
            guard()
            snap = checkpoint[arm]
            try:
                for b,x in zip(model.b_parameters(),snap['B'],strict=True):
                    b.copy_(x)
                post = [features(p,0,ids) for ids in s]
                packets = packed(p,pre,post,t)
                updated,centers,_ = worker.actual(packets,pre,post,state,mu,20)
                num = int(updated['counts'].sum())
                assert num==int(state['counts'].sum())+sum(map(len,s))
                _,w,bias = lda(centers,updated['scatter'],num)
                query = [score(features(p,0,ids),w,bias,cuts) for ids in v]
                assert all(len(x)==len(g) and x[:,0].min()>=cuts for x,g in zip(query,v,strict=True))
                test = score(test_features(p,t),w,bias,cuts)
                assert len(test)==ntest and test[:,0].unique().numel()==cuts+20
            finally:
                for b in model.b_parameters():
                    b.zero_()
            if arm=='E':
                vref,tref = query,test
            key = dict(seed=seed,stage=t,arm=arm)
            for k,(x,r) in enumerate(zip(query,vref,strict=True)):
                clients.append(dict(**key,slot=k,support=len(s[k]),**counts(x,r)))
            old = test[:,0]<cuts
            row = dict(**key,support=sum(map(len,s)),**geometry(snap,ref))
            for split,x,y in [('val',torch.cat(query),torch.cat(vref)),
                              ('old',test[old],tref[old]),('new',test[~old],tref[~old])]:
                row.update({f'{split}_{name}':value for name,value in counts(x,y).items()})
            row['samples'] = ntest
            row['hits'] = row['old_hits']+row['new_hits']
            rows.append(row)
    assert p.accesses['test_loaded']-test_before==len(ARMS)*ntest
    dump(by_client,clients)
    dump(path,rows)
    log('scored',seed,t,[(r['arm'],r['val_hits'],r['old_hits'],r['new_hits']) for r in rows])
