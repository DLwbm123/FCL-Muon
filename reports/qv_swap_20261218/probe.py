"""Two split interventions per receiver. Imports the frozen T2 replay, never trains."""
import math
import os
import time
from pathlib import Path
import torch
import entry as base
from blocks import ARMS, candidates
from limits import ROOT, guard
from references import read

PARENT=Path(os.environ['PARENT'])
T=2


def old(i,name):
    return read(PARENT/f'{name}_{i}.csv')


def anchors(i,seed,arm,book):
    receipt,=old(i,'verified')
    assert (receipt['seed'],receipt['arm'],receipt['phase'])==(str(seed),arm,'T2')
    assert int(receipt['native_matches'])==int(receipt['cases'])==4
    pts=[r for r in old(i,'points') if r['mode'] in ('native','shape')]
    geo=[r for r in old(i,'diag') if r['mode'] in ('native','shape')]
    assert len(pts)==8 and len(geo)==2
    for r in pts+geo:
        assert (int(r['seed']),r['arm'],int(r['stage']))==(seed,arm,T)
    raw=[r for r in pts if r['mode']=='native']
    d,=[r for r in geo if r['mode']=='native']
    base.check_native(raw,{k:float(d[k]) for k in ('U','I')},book)
    for r in pts:
        assert tuple(int(r[f])for f in ('samples','old_n','new_n'))==(1259,543,716)
    return pts,geo


def assignment(p,native,choices,side):
    values={k:choices['shape' if k[1]==side else 'native'][k] for k in choices['native']}
    base.assign(p.model,values)
    changed=unchanged=0
    motion=reference=0.
    maxerr=0.
    for i,a in p.model.adapters.items():
        A,bq,bv=native['layers'][i]
        assert torch.equal(a.A.cpu(),A)
        for label,after,before in [('q',a.Bq.cpu(),bq),('v',a.Bv.cpu(),bv)]:
            assert torch.equal(after,values[i,label])
            if label!=side:
                assert torch.equal(after,before)
                unchanged+=1
                continue
            w0=before.double()@A.double()
            w=after.double()@A.double()
            changed+=int(not torch.equal(after,before))
            motion+=float((w-w0).square().sum())
            reference+=float(w0.square().sum())
            maxerr=max(maxerr,float(abs(w.norm()/w0.norm()-1)))
    assert changed==unchanged==12 and maxerr<1e-5
    return dict(changed=changed,unchanged=unchanged,step=math.sqrt(reference),
                change=math.sqrt(motion),relative_change=math.sqrt(motion/reference),
                max_norm_relative=maxerr)


@torch.no_grad()
def evaluate_pair(i,seed,arm,book):
    guard()
    spec=('ir','rrs',seed,arm)
    native,choices,rows=candidates(seed,arm,T)
    known={(int(r['layer']),r['block']):r for r in old(i,'blocks')}
    assert len(known)==len(rows)==24
    for r in rows:
        prev=known[int(r['layer']),r['block']]
        assert int(prev['basis_equal'])==r['basis_equal']==1
        for k in ('norm','donor_norm','effective_rank','donor_rank','gap','spectrum_distance'):
            assert math.isclose(float(prev[k]),r[k],rel_tol=1e-7,abs_tol=1e-10),(i,k)
    key=base.prior.selected(spec)
    p,cpt,state,_=base.prior.restore(spec,key)
    assert cpt==20
    pre=base.prior.train_features(p,T)
    loaded=sum(len(x)for x,_ in pre)
    for (x,y),ids in zip(pre,p.manifest['partitions']['train'][T-1],strict=True):
        assert len(x)==len(ids) and torch.equal(y,torch.tensor([p.manifest['labels']['train'][u] for u in ids]))
    base.prior.install_factors(p.model,native,T)
    points,geom,checks=[],[],[]
    for side in ('q','v'):
        guard()
        tick=time.time()
        meta=dict(seed=seed,arm=arm,stage=T,mode=side+'_only')
        checksums=assignment(p,native,choices,side)
        estimated=math.sqrt(sum((r['norm']*r['spectrum_distance'])**2 for r in rows if r['block']==side))
        assert math.isclose(estimated,checksums['change'],rel_tol=1e-6)
        results,d,_=base.evaluate(p,T,pre,(state,state['means'],state),meta)
        assert d['mu_previous']==d['scatter_previous']==0
        assert len(results)==4
        assert results[0]['hits']==results[1]['hits']
        for r in results:
            assert (r['samples'],r['old_n'],r['new_n'])==(1259,543,716)
            assert r['old_hits']+r['new_hits']==r['hits']
        points.extend(results)
        geom.append(d)
        checks.append(dict(**meta,**checksums,basis_equal=24,anchors=4,
                spectrum_relative=max(r['fp32_spectrum_relative']for r in rows if r['block']==side),
                physical_relative=max(r['fp32_matrix_relative']for r in rows if r['block']==side)))
        base.dump(f'points_{i}',points)
        base.dump(f'diag_{i}',geom)
        print('point',i,len(geom),round(time.time()-tick,1),guard(),int(time.time()))
    total_train=loaded+2*sum(len(p.ids('train',j))for j in range(T))
    assert p.accesses==dict(train_loaded=total_train,test_loaded=2*1259),p.accesses
    for r in checks:
        r.update(**p.accesses,peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,2))
    base.dump(f'verified_{i}',checks)
    print('verified',i,guard(),int(time.time()))


if __name__=='__main__':
    assert __debug__ and torch.cuda.device_count()==1
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    assert uid.startswith('GPU-') and str(torch.cuda.get_device_properties(0).uuid).lower().replace('gpu-','')==uid[4:].lower()
    base.prior.setup()
    book={base.key(r):r for r in read(PARENT/'anchors.csv')}
    assert len(book)==216
    pts,geo=[],[]
    for i in range(6):
        a,b=anchors(i,i//2,ARMS[i%2],book)
        pts.extend(a)
        geo.extend(b)
    base.dump('prior_points',pts)
    base.dump('prior_diag',geo)
    print('anchors',len(pts),len(geo),guard(),int(time.time()))
    base.prior.Indexed.__getitem__=base.prior.lookup
    for i in range(6):
        if not (ROOT/f'verified_{i}.csv').exists():
            print('begin',i,guard(),int(time.time()))
            torch.cuda.reset_peak_memory_stats()
            evaluate_pair(i,i//2,ARMS[i%2],book)
            torch.cuda.empty_cache()
    print('complete',guard(),int(time.time()))
