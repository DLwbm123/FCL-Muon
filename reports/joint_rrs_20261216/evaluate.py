"""Once bases and all new branches are fixed, rebuild on S and count on V and test."""
import math
import torch
import worker
from limits import ROOT,guard
from engine import read,dump,log
from assess import score,counts
from trainer import CONTROL,NEW,restore,archived
from research.head_regmean.pilot import observe
from research.stat_ablation.oat import lda
from research.stat_ablation.oat_oracle import features,test_features
from research.stat_ablation.oat_replay import packed

FIELDS = ('n','hits','within','stolen','cross')
COMMON = ['seed','stage','arm','support','aggregate_F','relative_change','aggregate_angle_deg']
COMMON += [g+'_'+k for g in ('val','old','new') for k in FIELDS]+['samples','hits']


def to_int(row,cols):
    return {k:int(row[k]) for k in cols}


def geometry(snap,ref):
    a = snap['A'].double().repeat_interleave(2,dim=0)
    b = ref['A'].double().repeat_interleave(2,dim=0)
    u = snap['B'].double()
    v = ref['B'].double()
    uu = float(((u @ (a @ a.mT))*u).sum())
    vv = float(((v @ (b @ b.mT))*v).sum())
    uv = float(((u @ (a @ b.mT))*v).sum())
    cosine = uv/math.sqrt(uu*vv)
    return dict(aggregate_F=math.sqrt(uu),relative_change=math.sqrt(max(0.,uu+vv-2*uv)/vv),
                aggregate_angle_deg=math.degrees(math.acos(min(1.,max(-1.,cosine)))))


@torch.no_grad()
def evaluate(p,seed,t,s,v,state,mu):
    path = ROOT/f'sides_{seed}_{t}.csv'
    byclient = ROOT/f'clients_{seed}_{t}.csv'
    if path.exists():
        assert len(read(path))==7 and len(read(byclient))==70
        return
    model = p.model
    assert all(not b.count_nonzero() for b in model.b_parameters())
    cut = (t-1)*20
    snaps = {a:restore(seed,t,a) for a in NEW}
    base = archived(seed,t,'E')
    records = {r['arm']:r for r in read(CONTROL/f'scores_{seed}_{t}.csv')}
    cells = {(r['arm'],int(r['slot'])):r for r in read(CONTROL/f'val_{seed}_{t}.csv')}
    rows = [{k:records[a][k] for k in COMMON} for a in 'EW']
    clients = [dict(seed=seed,stage=t,arm=a,slot=k,support=len(s[k]),**to_int(cells[a,k],FIELDS))
               for a in 'EW' for k in range(10)]
    swaps = []
    nt = sum(len(p.ids('test',i)) for i in range(t))
    before = p.accesses['test_loaded']
    original = [a.A.detach().clone() for a in model.adapters.values()]
    with observe(model):
        pre = [features(p,0,ids) for ids in s]
        for arm in ('W',*NEW):
            guard()
            x = archived(seed,t,'W') if arm=='W' else snaps[arm]
            try:
                for a,f in zip(model.adapters.values(),x['A'],strict=True):
                    a.A.copy_(f)
                for b,f in zip(model.b_parameters(),x['B'],strict=True):
                    b.copy_(f)
                post = [features(p,0,ids) for ids in s]
                current,centers,_ = worker.actual(packed(p,pre,post,t),pre,post,state,mu,20)
                n = int(current['counts'].sum())
                assert n==int(state['counts'].sum())+sum(map(len,s))
                _,w,bias = lda(centers,current['scatter'],n)
                query = [score(features(p,0,ids),w,bias,cut) for ids in v]
                assert all(len(z)==len(ids) and z[:,0].min()>=cut for z,ids in zip(query,v,strict=True))
                if arm=='W':
                    for k,z in enumerate(query):
                        assert to_int(counts(z,z),FIELDS)==to_int(cells['W',k],FIELDS)
                    ref = query
                    continue
                test = score(test_features(p,t),w,bias,cut)
                assert len(test)==nt and test[:,0].unique().numel()==20*t
            finally:
                for a,f in zip(model.adapters.values(),original,strict=True):
                    a.A.copy_(f)
                for b in model.b_parameters():
                    b.zero_()
            key = dict(seed=seed,stage=t,arm=arm)
            row = dict(**key,support=sum(map(len,s)),**geometry(x,base))
            for k,(z,old) in enumerate(zip(query,ref,strict=True)):
                summary = counts(z,old)
                clients.append(dict(**key,slot=k,support=len(s[k]),**to_int(summary,FIELDS)))
                swaps.append(dict(**key,slot=k,**summary))
            old = test[:,0]<cut
            for group,z in [('val',torch.cat(query)),('old',test[old]),('new',test[~old])]:
                row.update({group+'_'+k:v for k,v in to_int(counts(z,z),FIELDS).items()})
            row.update(samples=nt,hits=row['old_hits']+row['new_hits'])
            rows.append(row)
    assert p.accesses['test_loaded']-before==len(NEW)*nt
    dump(ROOT/f'changes_{seed}_{t}.csv',swaps)
    dump(byclient,clients)
    dump(path,rows)
    log('scored',seed,t,[(r['arm'],int(r['val_hits']),int(r['old_hits']),int(r['new_hits'])) for r in rows])
