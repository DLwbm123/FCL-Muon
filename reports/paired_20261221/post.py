"""Read-only paired replay on held-out new examples after both T10 trajectories."""
import torch
import torch.nn.functional as fn
from study import ARM, ROOT, OUT, emit, guard, init, key, load, log, table


def current(p,t):
    data=[]
    for k in range(10):
        ids=p.ids('test',t-1,k)
        xs,ys=[],[]
        for x,y in p.loader(p.raw[1],ids,p.cfg['batch']):
            p.budget()
            xs.append(p.test_tf(x.to(p.device)))
            ys.append(y.to(p.device))
        label=torch.cat(ys)
        assert label.tolist()==[p.manifest['labels']['test'][i] for i in ids]
        assert label.min()>=20*(t-1) and label.max()<20*t
        data.append((xs,label))
    return data


def install(p,pair):
    a,b=pair
    for j,m in enumerate(p.model.adapters.values()):
        assert not m.merged
        m.A.copy_(a[j])
        m.Bq.copy_(b[j,:768])
        m.Bv.copy_(b[j,768:])


def output(p,unit,w,b):
    xs,y=unit
    z=torch.cat([fn.normalize(p.model.backbone.forward_features(x)[:,0],dim=1) for x in xs])
    scores=fn.linear(z.double(),w,b)
    assert torch.isfinite(scores).all()
    pred=scores.argmax(1)
    cut=len(w)-20
    margin=scores.gather(1,y[:,None]).flatten()-scores[:,:cut].amax(1)
    return pred==y,pred<cut,float(margin.mean())


def count(x):
    return int(x.sum())


def tally(t,r,k,weak,start,local,arms,actual):
    h0,_,m0=start
    local_hit,_,ml=local
    f=arms['F'][0]
    gain=~h0 & local_hit
    out=[]
    for name,(h,old,m) in arms.items():
        survived=count(gain & h)
        rescued=count(gain & ~f & h)
        extra=count(gain & f & ~h)
        assert survived==count(gain & f)+rescued-extra
        out.append(dict(**key(t,r),slot=k,candidate=name,weak=weak,n=len(h),start=count(h0),
             local=count(local_hit),after=count(h),gain=count(gain),local_lost=count(h0 & ~local_hit),
             kept=survived,lost=count(gain)-survived,lost_old=count(gain & old),
             rescued=rescued,extra_lost=extra,stage_kept=count(gain & actual),
             kept_to_end=count(gain & h & actual),final_hits=count(actual),
             margin_gain=m-m0,local_margin_gain=ml-m0))
    return out


@torch.no_grad()
def main():
    assert all((ROOT/f'done.0.{i}').is_file() for i in (0,1))
    p=init()
    rows=[]
    for t in range(2,11):
        batches=current(p,t)
        _,w,b=torch.load(OUT/f'head{t:02}.pt',map_location='cpu',weights_only=True)
        w,b=w.to(p.device),b.to(p.device)
        final=torch.load(OUT/f'actual{t:02}.pt',map_location='cpu',weights_only=True)
        stage=table(OUT/f'stage{t:02}.csv')[0]
        assert len(final)==int(stage['new_n']) and int(final.sum())==int(stage['new_hits'])
        actual=final.to(p.device).split([len(y) for xs,y in batches])
        for r in range(1,6):
            guard()
            pt=load(t,r)
            pred=table(OUT/f'pred{t:02}_{r}.csv')
            assert len(pred)==10 and sum(int(v['weak']) for v in pred)==1
            aa=pt['F'][0]
            for j,m in enumerate(p.model.adapters.values()):
                m.start(aa[j])
            start=[output(p,u,w,b) for u in batches]
            local=[]
            results={}
            for k,unit in enumerate(batches):
                install(p,(aa,pt['local'][k]))
                local.append(output(p,unit,w,b))
            for name in ('F','D','M'):
                install(p,pt[name])
                results[name]=[output(p,u,w,b) for u in batches]
            for k,row in enumerate(pred):
                assert int(row['slot'])==k
                flags={name:v[k] for name,v in results.items()}
                rows.extend(tally(t,r,k,int(row['weak']),start[k],local[k],flags,actual[k]))
            install(p,pt[ARM])
            for m in p.model.adapters.values():
                m.merge()
        log('replayed',ARM,t,len(rows),guard())
    ck=torch.load(OUT/'latest.pt',map_location='cpu',mmap=True,weights_only=False)
    assert ck['state']['phase']=='complete' and ck['identity']==p.identity
    names={id(a):name for name,a in p.model.named_parameters()}
    err=max(float((m.base.weight.cpu()-ck['model'][names[id(m.base.weight)]]).abs().max())
            for m in p.model.adapters.values())
    assert err==0 and len(rows)==1350
    emit(OUT/'retention.csv',rows)
    emit(OUT/'check.csv',[dict(track=ARM,seed=0,rounds=45,stages=9,rows=len(rows),max_abs=err)])
    log('verified',ARM,err,guard())


if __name__=='__main__':
    main()
