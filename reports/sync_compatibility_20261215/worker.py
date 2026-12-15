"""Synchronous paired diagnostics. The online state never consumes oracle outputs."""
import csv
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.nn.functional import linear

from fcl.adapter_factors import install_factors
from fcl.data import Indexed
from research.stat_ablation.oat import lda
from research.stat_ablation.oat_oracle import accuracy, oracle, train_features, test_features
from research.stat_ablation.oat_replay import packed
from research.stat_ablation.runtime import build, setup
from research.stat_ablation.statistics import merge
from reports.transport_width_20261206.replay import choose_weights, fit, nested_basis
from heads import count, export
from limits import ROOT, guard
from prepare import FIELDS
from fitcheck import diagnose


def plan():
    # Pair all four trajectories for a seed before advancing to the next seed.
    for seed in range(3):
        for basis in ('rrs','pca'):
            for arm in ('adamw','equal'):
                yield 'ir',basis,seed,arm
    for arm in ('half','three_quarters'):
        yield 'ir','rrs',2,arm
    for arm in ('adamw','equal'):
        yield 'cifar','rrs',1,arm


def folder(k):
    return Path(os.environ[k])


def paths(key,t):
    data,basis,seed,arm=key
    idx=int(arm=='equal')
    if data=='cifar':
        lane=1-idx
        sub=folder('SOURCE_ARCHIVE' if t<=(8 if lane else 9) else 'PREVIOUS')/str(lane)
    elif basis=='pca':
        sub=folder('ARCHIVE')/str({0:4,1:6,2:2}[seed]+idx)
    elif arm in ('half','three_quarters'):
        sub=folder('SCALED')/str(int(arm=='three_quarters'))
    elif arm=='adamw' and seed in (0,1):
        return folder(f'CACHE{seed}')/f'cache{t:02}.pt'
    else:
        sub=folder('PATH'+str(2+seed if idx else 6))
    return sub/f'factors_{t:02}.pt'


def selected(key):
    data,basis,seed,arm=key
    with (ROOT/'control.csv').open() as f:
        rows={int(r['stage']): r for r in csv.DictReader(f)
              if (r['dataset'],r['basis'],int(r['seed']),r['arm'])==key}
    assert sorted(rows)==list(range(1,11))
    return rows


def compare(data,ref,fields,location):
    bad={f:(int(data[f]),int(ref[f])) for f in fields if int(data[f])!=int(ref[f])}
    if bad:
        raise ValueError((location,bad))


def check_source(key,controls):
    data,basis,seed,arm=key
    for t in range(2,11):
        p=paths(key,t)
        assert p.is_file(), (key,t)
        if p.name.startswith('cache'):
            meta=json.loads((p.parent/'V0.json').read_text())
            assert meta['mode']=='A0' and meta['seed']==seed and meta['status']=='completed'
            continue
        receipt=json.loads(p.with_name(f'stage{t:02}.json').read_text())
        if arm in ('half','three_quarters'):
            assert receipt['arm']==arm and receipt['stage']==t
            record=receipt
        elif data=='ir' and basis=='rrs' and seed<2:
            assert receipt['task']==t and receipt['seed']==seed
            record=receipt[arm]
        else:
            assert (receipt['seed'],receipt['stage'],receipt['basis'],receipt['arm'])==(seed,t,basis,arm)
            if data=='cifar':
                assert receipt['condition']=='cifar'
            record=receipt['counts']
        compare(record,controls[t],FIELDS,(key,t,'receipt'))
    if not paths(key,10).name.startswith('cache'):
        assert paths(key,10).with_name('latest.pt').is_file()


# Pixel cache is local to a process and to a dataset. It preserves the original
# float conversion and every mini-batch boundary. Never saved to disk.
GET = Indexed.__getitem__
PIXELS = {}
SIGNATURE = None


def attach(raw):
    global SIGNATURE
    signature = tuple(tuple(map(str,d.paths)) for d in raw) if hasattr(raw[0],'paths') else None
    if signature != SIGNATURE or signature is None:
        PIXELS.clear()
        SIGNATURE=signature
    for split,d in enumerate(raw):
        d.slot=split


def lookup(self,i):
    k=(self.raw.slot,self.indices[i])
    if k not in PIXELS:
        x,y=GET(self,i)
        tmp=x.mul(255).round().to(torch.uint8).contiguous()
        if not torch.equal(tmp.float().div_(255.),x):
            raise ArithmeticError('Input conversion changed a pixel')
        PIXELS[k]=(tmp,int(y))
        return x,y
    tmp,y=PIXELS[k]
    assert y==self.raw.targets[k[1]]
    return tmp.float().div_(255.),y


def actual(packets,pre,post,state,mu,cpt):
    basis=nested_basis()
    nxt,_,_,_,(T,b)=merge(packets,state,basis[:,:64].contiguous(),mode='full',return_map=True)
    pairs=[]
    for (x,y),(z,label) in zip(pre,post,strict=True):
        assert torch.equal(y,label)
        pairs.append((x.double(),z.double()-x.double()))
    weights,band,_=choose_weights(pairs,state)
    A,d=fit(pairs,basis,None if math.isinf(band) else weights)[0][64]
    updated=torch.cat((mu @ A.T+d,nxt['means'][-cpt:]))
    return nxt,updated,((A,d),(T,b))


def drift_metrics(previous,truth,maps,cpt,key):
    old=previous['means']
    now=truth['means'][:-cpt]
    raw=float((now-old).square().sum())
    assert raw>0 and len(old)==len(now)
    rows=[]
    for mode,(A,d) in zip(('oat64','equal_weight'),maps,strict=True):
        diff=now-(old@A.T+d)
        ss=float(diff.square().sum())
        rows.append(dict(**key,mode=mode,old_classes=len(old),raw_ss=raw,residual_ss=ss,
                         drift_rms=math.sqrt(raw/len(old)),residual_rms=math.sqrt(ss/len(old)),ratio=ss/raw))
    return rows


def scores(z,y,state,mu,truth,cpt,ctrl,key):
    assert torch.equal(truth['counts'],state['counts'])
    assert torch.equal(mu[-cpt:],truth['means'][-cpt:])
    cells={'actual':(mu,state['scatter']),'center':(truth['means'],state['scatter']),
           'scatter':(mu,truth['scatter']),'joint':(truth['means'],truth['scatter']),
           'full':(state['means'],state['scatter'])}
    x=z.float().cuda()
    ans=[]
    for cname,(mean,scatter) in cells.items():
        _,w,b=lda(mean,scatter,state['counts'].sum())
        scores=linear(x,w.float().cuda(),b.float().cuda()).cpu()
        assert scores.isfinite().all()
        if cname=='actual':
            base=scores.argmax(1)==y
        r=count(scores,y,len(mean)-cpt,base)
        if cname=='actual':
            compare(r,ctrl,FIELDS,(key,cname))
        if cname=='joint' and ctrl['joint_hits']:
            compare(r,{k:ctrl['joint_'+k] for k in FIELDS[:6]},FIELDS[:6],(key,cname))
        for group in ('old','new'):
            assert r[group+'_hits']-int(ctrl[group+'_hits'])==r[group+'_gain']-r[group+'_loss']
        ans.append(dict(**key,cell=cname,**r))
    return ans


def restore(key,control):
    data,_,seed,_=key
    src=folder('REF1' if data=='cifar' else f'BASE{seed}')
    os.environ.update(STUDY_ROOT=str(src))
    clock=json.loads((ROOT/'clock.json').read_text())
    clock['deadline']-=180
    p=build(clock)
    assert p.cfg['seed']==seed and p.cfg['rank']==32 and p.cfg['alpha']==.05
    assert p.cfg['clients']==10 and p.cfg['route']['mode']=='rrs' and p.cfg['head_rank']==64
    cpt=p.cfg['cpt']
    assert cpt==(10 if data=='cifar' else 20)
    p.out=ROOT
    os.environ['STUDY_ROOT']=str(ROOT)
    cp=torch.load(src/'src/runs/rrs_shared/T1.pt',map_location='cpu',weights_only=False)
    assert cp['identity']==p.identity and cp['config']==p.cfg and cp['state']['merges']==[0]
    assert cp['state']['task']==1
    p.model.add_head(cpt)
    p.model.load_state_dict(cp['model'],strict=True)
    for k,a in p.model.adapters.items():
        a.merged=cp['merged_flags'][k]
        assert a.merged
    p.model.eval()
    cm=torch.tensor(cp['state']['stages'][0]['branch_readouts']['full']['confusion'])
    first=accuracy(cm,cpt)
    first.update(old_within_hits=0,old_to_new=0,new_to_old=0)
    compare(first,control[1],FIELDS,(key,1))
    if control[1]['joint_hits']:
        compare(first,{k:control[1]['joint_'+k] for k in FIELDS[:6]},FIELDS[:6],(key,1,'joint'))
    attach(p.raw)
    return p,cpt,cp['state']['stat_branches']['full'],first


@torch.no_grad()
def replay(i,key):
    data,basis,seed,arm=key
    name=dict(dataset=data,basis=basis,seed=seed,arm=arm)
    ctrl=selected(key)
    p,cpt,state,first=restore(key,ctrl)
    truth=state
    mu=state['means']
    cached=paths(key,2).name.startswith('cache')
    tables={'counts':[dict(**name,stage=1,cell=cell,**first,new_within_hits=first['hits'],
                          old_gain=0,old_loss=0,new_gain=0,new_loss=0)
                     for cell in ('actual','center','scatter','joint','full')],
            'old':[],'clients':[],'fit':[]}
    loaded=0
    checks=[]
    for t in range(2,11):
        guard()
        start=time.time()
        k=dict(**name,stage=t)
        path=paths(key,t)
        if cached:
            buf=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
            assert buf['task']==t
            pre,post=buf['older'],buf['groups'][-1]
        else:
            pre=train_features(p,t)
            payload=torch.load(path,map_location='cpu',weights_only=True)
            assert payload['task']==t and len(payload['layers'])==12
            install_factors(p.model,payload,t)
            post=train_features(p,t)
        for (x,y),ids in zip(pre,p.manifest['partitions']['train'][t-1],strict=True):
            assert len(ids)==len(x) and torch.equal(y,torch.tensor([p.manifest['labels']['train'][u] for u in ids]))
        packets=packed(p,pre,post,t)
        nxt,centers,maps=actual(packets,pre,post,state,mu,cpt)
        assert int(nxt['counts'].sum())==sum(len(p.ids('train',j)) for j in range(t))
        # Prediction test gets no old images, oracle moments or labels from test.
        fitrows,customer,err=diagnose(pre,post,state,k)
        checks.append(err)
        tables['clients'].extend(customer)
        tables['fit'].extend(fitrows)
        # Privileged statistics below cannot modify the next deployable state.
        groups=buf['groups'] if cached else [train_features(p,j) for j in range(1,t)]+[post]
        _,fresh,_=oracle(p,groups)
        tables['old'].extend(drift_metrics(truth,fresh,maps,cpt,k))
        z,y=buf['test'] if cached else test_features(p,t)
        rows=scores(z,y,nxt,centers,fresh,cpt,ctrl[t],k)
        tables['counts'].extend(rows)
        state,mu,truth=nxt,centers,fresh
        if not cached:
            loaded+=int(nxt['counts'].sum())+len(p.ids('train',t-1))
            for a in p.model.adapters.values():
                a.merge()
        del groups,z,y,pre,post,packets
        if cached:
            del buf
        for dataset,records in tables.items():
            export(ROOT/f'{dataset}_{i}.csv',records)
        print('matched',i,t,round(time.time()-start,3),guard(),int(time.time()))
    test_loaded=0 if cached else sum(int(ctrl[t]['samples']) for t in range(2,11))
    assert p.accesses==dict(train_loaded=loaded,test_loaded=test_loaded),p.accesses
    delta=''
    if not cached:
        final=torch.load(paths(key,10).with_name('latest.pt'),map_location='cpu',weights_only=False,mmap=True)
        assert final['state']['merges']==list(range(10))
        delta=max(float((a.base.weight.cpu()-final['model'][f'backbone.blocks.{j}.attn.qkv.base.weight']).abs().max())
                  for j,a in p.model.adapters.items())
        assert delta==0.
    export(ROOT/f'verified_{i}.csv',[dict(**name,source='cache' if cached else 'factors',
           stages_matched=10,joint_checked=sum(bool(r['joint_hits']) for r in ctrl.values()),
           terminal_abs=delta,max_fold_check=max(checks),**p.accesses)])
    print('done',i,guard(),int(time.time()))


if __name__=='__main__':
    assert __debug__ and torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    assert str(torch.cuda.get_device_properties(0).uuid).lower().replace('gpu-','')==os.environ['CUDA_VISIBLE_DEVICES'][4:].lower()
    setup()
    for key in plan():
        check_source(key,selected(key))
    print('archives checked',len(list(plan())),int(time.time()))
    Indexed.__getitem__=lookup
    for i,key in enumerate(plan()):
        if not (ROOT/f'verified_{i}.csv').exists():
            print('begin',i,guard(),int(time.time()))
            replay(i,key)
            torch.cuda.empty_cache()
    print('complete',guard(),int(time.time()))
