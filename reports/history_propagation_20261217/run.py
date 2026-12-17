"""Immutable-trajectory readouts. Only actual feeds the next stage."""
import os
import json
import time
import math
import torch
from torch.nn.functional import linear
import worker as prior
from design import configure
from limits import ROOT, guard
from references import PLAN, CELLS, KEY, COUNTS, read, ident, save


def write(stem,i,rows):
    target=ROOT/f'{stem}_{i}.csv'
    tmp=target.with_suffix('.part')
    save(tmp,rows)
    tmp.replace(target)


def base_key(spec):
    _,basis,s,a=spec
    return ('ir',basis,s,a)


def path(spec,t):
    cond,_,s,a=spec
    if cond=='default':
        return prior.paths(base_key(spec),t)
    lane={'alpha':3,'partial':5}[cond]+int(a=='adamw')
    root=prior.folder('SOURCE_ARCHIVE' if t<=4 else 'PREVIOUS')
    return root/str(lane)/f'factors_{t:02}.pt'


def sources(spec,refs):
    cond,b,s,a=spec
    key=base_key(spec)
    if cond=='default':
        prior.check_source(key,prior.selected(key))
        return
    for t in range(2,11):
        f=path(spec,t)
        assert f.is_file() and (t!=10 or f.with_name('latest.pt').is_file())
        row=json.loads(f.with_name(f'stage{t:02}.json').read_text())
        assert (row['condition'],row['basis'],row['seed'],row['arm'],row['stage'])==spec+(t,)
        prior.compare(row['counts'],refs[spec+(t,'actual')],prior.FIELDS,(spec,t,'receipt'))


def check_counts(spec,t,row,refs):
    key=spec+(t,row['cell'])
    if key not in refs:
        return 0
    ref=refs[key]
    prior.compare(row,ref,[k for k in COUNTS if ref[k]!=''],key)
    return 1


def energies(prefix,prev,carried,local,total,divisor):
    def sq(x):
        return float(x.double().square().sum())/divisor
    v0,vc,vr,vt=map(sq,(prev,carried,local,total))
    cross=2*float((carried.double()*local.double()).sum())/divisor
    assert all(math.isfinite(x) for x in (v0,vc,vr,vt,cross))
    assert math.isclose(vc+vr+cross,vt,rel_tol=1e-8,abs_tol=1e-12)
    return {prefix+'_'+k:v for k,v in dict(previous=v0,propagated=vc,innovation=vr,
             cross=cross,total=vt,amplification=vc/v0 if v0>0 else '').items()}


def states(t,prev,mu,truth_prev,nxt,updated,truth,maps,cpt):
    (A,b),(T,_)=maps
    S=nxt['scatter']
    assert torch.equal(truth['counts'],nxt['counts'])
    assert torch.equal(updated[-cpt:],truth['means'][-cpt:])
    # Preserve the actual affine fits. Only the preceding input state changes.
    step_mu=torch.cat([truth_prev['means']@A.T+b,updated[-cpt:]])
    step_S=S+T@(truth_prev['scatter']-prev['scatter'])@T.T
    step_S=(step_S+step_S.T)/2
    m0=mu-truth_prev['means']
    mc=(updated-step_mu)[:-cpt]
    mr=(step_mu-truth['means'])[:-cpt]
    mt=(updated-truth['means'])[:-cpt]
    assert torch.allclose(mc,m0@A.T,atol=1e-10,rtol=1e-8)
    prev_S=prev['scatter']-truth_prev['scatter']
    carried=S-step_S
    assert torch.allclose(carried,T@prev_S@T.T,atol=1e-9,rtol=1e-8)
    if t==2:
        assert torch.equal(mu,truth_prev['means']) and torch.equal(S,step_S)
        assert torch.equal(updated,step_mu)
    d=energies('mu',m0,mc,mr,mt,len(mc))
    d.update(energies('scatter',prev_S,carried,step_S-truth['scatter'],S-truth['scatter'],1))
    return [(updated,S),(step_mu,step_S),(truth['means'],truth['scatter'])],d


def margins(scores,y,cut):
    # FP32 logits, FP64 subtraction. Preserve argmax tie handling for all hit counts.
    a=scores.double()
    truth=a.gather(1,y[:,None]).flatten()
    a.scatter_(1,y[:,None],-torch.inf)
    gap=truth-a.amax(1)
    assert torch.isfinite(gap).all()
    good=scores.argmax(1)==y
    assert (good[gap>0]).all() and not good[gap<0].any()
    return dict(old_margin=float(gap[y<cut].mean()),new_margin=float(gap[y>=cut].mean()))


def scores(z,y,branches,ntrain,cut,meta):
    x=z.float().cuda()
    results=[]
    for cell,(mu,S) in zip(CELLS,branches,strict=True):
        _,w,b=prior.lda(mu,S,ntrain)
        logits=linear(x,w.float().cuda(),b.float().cuda()).cpu()
        assert torch.isfinite(logits).all() and logits.shape==(len(y),len(mu))
        pred=logits.argmax(1)==y
        if cell=='actual':
            base=last=pred
        c=prior.count(logits,y,cut,base)
        adj=prior.count(logits,y,cut,last)
        row=dict(**meta,cell=cell,**{k:c[k]for k in COUNTS},**margins(logits,y,cut))
        for field in ('old_gain','old_loss','new_gain','new_loss'):
            row['adj_'+field]=adj[field]
        if results:
            for group in ('old','new'):
                k=group+'_hits'
                assert row[k]-results[-1][k]==adj[group+'_gain']-adj[group+'_loss']
                assert row[k]-results[0][k]==c[group+'_gain']-c[group+'_loss']
        if cell=='one_step' and meta['stage']==2:
            assert torch.equal(last,pred)
        last=pred
        results.append(row)
    return results


def composition(pre,previous_n):
    # Empirical mutual information between client and class, in nats, on current training data.
    vals=torch.stack([torch.bincount(y,minlength=200) for _,y in pre]).double()
    counts=vals.sum(0)
    tab=vals[:,counts>0]
    assert tab.shape[1]==20
    f=tab/tab.sum()
    base=f.sum(0,keepdim=True)*f.sum(1,keepdim=True)
    nz=f>0
    mi=float((f[nz]*(f[nz]/base[nz]).log()).sum())
    return dict(train_current=int(tab.sum()),train_history=previous_n,clients=len(pre),
                label_mi=mi,mean_classes=float((tab>0).sum(1).double().mean()))


@torch.no_grad()
def replay(i,spec,refs):
    cond,basis,seed,arm=spec
    meta=dict(zip(KEY[:4],spec))
    key=base_key(spec)
    p,cpt,prev,first=prior.restore(key,prior.selected(key))
    roster=configure(p,cond) if cond!='default' else {}
    mu=prev['means']
    truth_prev=prev
    cache=path(spec,2).name.startswith('cache')
    first.update(new_within_hits=first['hits'],old_gain=0,old_loss=0,new_gain=0,new_loss=0)
    data=[dict(**meta,stage=1,cell=c,**{k:first[k]for k in COUNTS},old_margin='',new_margin='',
               adj_old_gain=0,adj_old_loss=0,adj_new_gain=0,adj_new_loss=0)for c in CELLS]
    checked=sum(check_counts(spec,1,r,refs)for r in data)
    diagnostics=[]
    loaded=test_loaded=0
    for t in range(2,11):
        guard()
        clock=time.time()
        f=path(spec,t)
        if cond!='default':
            receipt=json.loads(f.with_name(f'stage{t:02}.json').read_text())
            assert receipt['roster']==(list(roster[t]) if t in roster else None)
        if cache:
            buf=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
            assert buf['task']==t
            pre,post=buf['older'],buf['groups'][-1]
        else:
            pre=prior.train_features(p,t)
            payload=torch.load(f,map_location='cpu',weights_only=True)
            assert payload['task']==t and len(payload['layers'])==12
            prior.install_factors(p.model,payload,t)
            post=prior.train_features(p,t)
        for (x,y),ids in zip(pre,p.manifest['partitions']['train'][t-1],strict=True):
            assert len(x)==len(ids) and torch.equal(y,torch.tensor([p.manifest['labels']['train'][u] for u in ids]))
        pop=composition(pre,int(prev['counts'].sum()))
        assert pop['clients']==(8 if cond=='partial' else 10)
        nxt,updated,maps=prior.actual(prior.packed(p,pre,post,t),pre,post,prev,mu,cpt)
        assert int(nxt['counts'].sum())==sum(len(p.ids('train',j))for j in range(t))==pop['train_current']+pop['train_history']
        # Only this block reads historical train images. Never feed fresh states back.
        groups=buf['groups'] if cache else [prior.train_features(p,j)for j in range(1,t)]+[post]
        _,truth,_=prior.oracle(p,groups)
        branches,d=states(t,prev,mu,truth_prev,nxt,updated,truth,maps,cpt)
        z,y=buf['test'] if cache else prior.test_features(p,t)
        parts=scores(z,y,branches,nxt['counts'].sum(),(t-1)*cpt,dict(**meta,stage=t))
        checked+=sum(check_counts(spec,t,r,refs)for r in parts)
        diagnostics.append(dict(**meta,stage=t,old_classes=(t-1)*cpt,**pop,**d))
        data.extend(parts)
        prev,mu,truth_prev=nxt,updated,truth
        if cache:
            del buf
        else:
            loaded+=int(nxt['counts'].sum())+len(p.ids('train',t-1))
            test_loaded+=int(refs[spec+(t,'actual')]['samples'])
            for adapter in p.model.adapters.values():
                adapter.merge()
        del groups,z,y,pre,post,branches
        write('points',i,data)
        write('diag',i,diagnostics)
        print('stage',i,t,round(time.time()-clock,2),guard(),int(time.time()))
    assert p.accesses==dict(train_loaded=loaded,test_loaded=test_loaded),p.accesses
    delta=''
    if not cache:
        final=torch.load(path(spec,10).with_name('latest.pt'),map_location='cpu',weights_only=False,mmap=True)
        assert final['state']['merges']==list(range(10))
        delta=max(float((a.base.weight.cpu()-final['model'][f'backbone.blocks.{j}.attn.qkv.base.weight']).abs().max())
                  for j,a in p.model.adapters.items())
        assert delta==0.
    assert len(data)==30 and len(diagnostics)==9
    write('verified',i,[dict(**meta,source='cache' if cache else 'factors',stages=10,
             readouts=len(data),matched=checked,terminal_abs=delta,**p.accesses,
             peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1))])
    print('done',i,checked,guard(),int(time.time()))


if __name__=='__main__':
    assert __debug__ and torch.cuda.device_count()==1
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    assert uid.startswith('GPU-') and str(torch.cuda.get_device_properties(0).uuid).lower().replace('gpu-','')==uid[4:].lower()
    prior.setup()
    ref={ident(r):r for r in read(ROOT/'anchors.csv')}
    assert len(ref)==360
    for spec in PLAN:
        sources(spec,ref)
    print('verified',len(PLAN),int(time.time()))
    prior.Indexed.__getitem__=prior.lookup
    for i,spec in enumerate(PLAN):
        if not (ROOT/f'verified_{i}.csv').exists():
            print('begin',i,guard(),int(time.time()))
            torch.cuda.reset_peak_memory_stats()
            replay(i,spec,ref)
            torch.cuda.empty_cache()
    print('complete',guard(),int(time.time()))
