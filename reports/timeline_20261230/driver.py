"""Fixed-trajectory, history-aware readout study. All maps are fit on current training data."""
import gc
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import linear

import maps
import sequence as sq
from sequence import guard, ROOT, save, log, worker, observe, features, stage, base, setup
from research.stat_ablation.oat import lda

SOURCE=Path(os.environ['SEQUENCE_ROOT'])
PAIRED=Path(os.environ['PAIRED_ROOT'])
BRANCHES=('FF','KD')


def read(path):
    return json.loads(path.read_text())


def array(x):
    return x.detach().cpu().numpy().astype(np.float64)


def name(branch,arm):
    return branch if arm=='Base' else branch+'_'+arm


def factors(branch,t,P,inputs):
    seed=0
    if t==1 or branch=='FF':
        stem=SOURCE/f'cache_{seed}_{t}'
    else:
        record=read(PAIRED/f'fit_{seed}_{t}.json')
        assert record['coefficient']==1 and record['frozen']
        tag=record['tag']
        assert Path(tag).name==tag
        stem=PAIRED/tag
    audit=read(stem.with_suffix('.json'))
    assert audit['sizes']==list(map(len,P)) and audit['visits']==25*sum(map(len,P))
    assert audit['perm']==base.permutations(seed,t) and len(audit['rounds'])==5
    assert max(audit['errors'].values())<=1e-5
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as f:
        assert np.array_equal(inputs[2],f['A'])
        return f['A'].astype(np.float32),f['f'].astype(np.float32)


class Archive:
    """Reconstitute former task-end encoders using just their A and B factors."""
    def __init__(self):
        self.p=sq.load(0)
        self.layers=list(self.p.model.adapters.values())
        self.initial=[a.base.weight.detach().cpu().clone() for a in self.layers]
        self.saved=[]

    @torch.no_grad()
    def older(self,p,t,P,labels):
        assert len(self.saved)==t-1
        for a,w in zip(self.layers,self.initial,strict=True):
            assert a.merged and not a.collect
            a.base.weight.copy_(w)
        images=[]
        for s,(A,B) in enumerate(self.saved,1):
            for a,v in zip(self.layers,A,strict=True):
                a.start(torch.from_numpy(v))
            stage.install(self.p,B)
            if s<t-1:
                guard()
                with observe(self.p.model):
                    obs=[features(self.p,0,g) for g in P]
                assert all(np.array_equal(y.numpy(),l) for (_,y),l in zip(obs,labels,strict=True))
                images.append([array(x) for x,_ in obs])
            for a in self.layers:
                a.merge()
        assert all(torch.equal(a.base.weight,h.base.weight)
                   for a,h in zip(self.layers,p.model.adapters.values(),strict=True))
        return images

    def add(self,A,B):
        assert A.shape==(12,32,768) and B.shape==(24,768,32)
        self.saved.append((A,B))
        return A.nbytes+B.nbytes


class Assessment:
    """Development means are only used by this reporting object, after all fitting."""
    def __init__(self):
        self.initial=[]

    def measure(self,track,means,t,x,y):
        centers=np.stack([x[y==i].mean(0) for i in range(t*20)])
        self.initial.append(centers[-20:])
        out=[]
        for m in maps.CENTERS:
            paired=track.recover(self.initial,m)
            assert np.array_equal(paired[-20:],centers[-20:])
            for j in range(t-1):
                k=slice(20*j,20*j+20)
                def loss(z):
                    return float(np.square(z[k]-centers[k]).sum(1).mean())
                out.append(dict(mode=m,cohort=j+1,age=t-j-1,paired=loss(paired),training=loss(means[m])))
        return out


class Carrier:
    def __init__(self,key):
        self.key=key
        self.p=sq.load(0)
        self.past=Archive()
        self.state=self.mu=None
        self.track=maps.History(array(self.p.R))
        self.measure=Assessment()

    @torch.no_grad()
    def fit(self,t,P,n):
        p=self.p
        inputs,pre=sq.initialize(p,0,t,P)
        A,B=factors(self.key,t,P,inputs)
        h,nxt,mu,_,step,post=sq.head(p,t,P,pre,self.state,self.mu,B)
        assert int(nxt['counts'].sum())==n
        labels=[y.numpy() for _,y in pre]
        assert all(np.all((t-1)*20<=a) and np.all(a<t*20) for a in labels)
        older=self.past.older(p,t,P,labels)
        size=self.past.add(A,B)
        assert size==3538944
        maps_step=[array(x) for x in step] if step is not None else None
        means,info=self.track.update(array(mu),array(nxt['counts']),
                         None if t==1 else array(self.state['scatter']),array(nxt['scatter']),
                         maps_step,[array(x) for x,_ in pre],[array(x) for x,_ in post],labels,older)
        heads={}
        for arm,(m,s) in maps.ARMS.items():
            if arm=='Base' or t==1:
                heads[arm]=h
                continue
            _,w,b=lda(torch.from_numpy(means[m]),torch.from_numpy(self.track.scatter[s]),n)
            heads[arm]=(w.cuda().float(),b.cuda().float())
        self.state,self.mu=nxt,mu
        assert not p.accesses['test_loaded'] and not self.past.p.accesses['test_loaded']
        return (B,heads,means),dict(factor_bytes=size,**info)

    @torch.no_grad()
    def evaluate(self,t,trained,dev,y):
        B,heads,means=trained
        stage.install(self.p,B)
        with observe(self.p.model):
            x,labels=features(self.p,0,dev)
            assert np.array_equal(labels.numpy(),y)
            raw=x.cuda().float()
            scores={name(self.key,k):linear(raw,*h).cpu().numpy() for k,h in heads.items()}
        diagnostics=self.measure.measure(self.track,means,t,array(x),y)
        if t<=2:
            for k in ('Cross','Offset','Direct'):
                assert np.array_equal(scores[name(self.key,k)].argmax(1),scores[self.key].argmax(1))
        sq.commit(self.p,t,B,self.state,self.mu)
        assert not self.p.accesses['test_loaded']
        return scores,diagnostics


def run():
    carriers={k:Carrier(k) for k in BRANCHES}
    train=set()
    dev=[]
    previous={}
    for t in range(1,11):
        guard()
        tm=time.monotonic()
        worker.PIXELS.clear()
        p=carriers['FF'].p
        P,V=sq.partition(p,0,t)
        assert (P,V)==sq.partition(carriers['KD'].p,0,t)
        train.update(sum(P,[]))
        dev.extend(sum(V,[]))
        assert not train.intersection(dev) and len(set(dev))==len(dev)
        assert len(train)+len(dev)==sum(len(p.ids('train',j)) for j in range(t))
        log('begin',0,t,len(train),len(dev),guard())
        trained,report={},{}
        for k,obj in carriers.items():
            trained[k],report[k]=obj.fit(t,P,len(train))
            log('fit',k,t,guard())
        worker.PIXELS.clear()
        scores,errors={},{}
        y=np.array([p.manifest['labels']['train'][i] for i in dev])
        for k,obj in carriers.items():
            pred,errors[k]=obj.evaluate(t,trained[k],dev,y)
            scores.update(pred)
        assert len(scores)==len(BRANCHES)*len(maps.ARMS)
        # Retain the same second reference as the training comparison.
        scores['FW']=scores['KD']
        previous,rows=sq.summarize(scores,y,20*(t-1),previous)
        rows.pop('FW')
        for row in rows.values():
            for old,new in [('common_w','share_kd'),('both_kept','shared_kd_kept'),('peer_kept','kd_kept')]:
                row[new]=row.pop(old)
        fname=f'point_0_{t}.json'
        archive=read(PAIRED/fname)
        assert archive['seed']==0 and archive['task']==t and archive['verified'] and archive['matched']
        assert list(map(len,P))==archive['train_sizes'] and list(map(len,V))==archive['dev_sizes']
        assert not archive['test_loaded']
        for k in BRANCHES:
            assert rows[k]==archive['rows'][k], ('reference mismatch',k,t)
            if t>1:
                masses=[v['paired'] for v in errors[k] if v['mode']=='Chain']
                ref=archive['diagnostics'][k]['evaluation']['old_carry']
                assert abs(np.mean(masses)-ref)<1e-8
        doc=dict(seed=0,task=t,train_total=len(train),dev_total=len(dev),steps=0,test_loaded=0,
                 fit=report,ages=errors,rows=rows,verified=True)
        if (ROOT/fname).is_file():
            assert read(ROOT/fname)==doc
        else:
            save(fname,doc)
        log('point',0,t,[(a,rows[a]['hits']) for a in ('FF','FF_Cross','KD','KD_Cross','KD_CrossBudget')],
            round(time.monotonic()-tm),guard())
        del trained,scores,errors,pred
        gc.collect()
    assert len(train)==19330 and len(dev)==4670
    assert all(obj.p.s['history'].committed==set(range(10)) for obj in carriers.values())
    save('end_0.json',dict(seed=0,steps=0,train=len(train),dev=len(dev),test_loaded=0,committed=list(range(10))))


if __name__=='__main__':
    assert torch.cuda.device_count()==1 and len({p.resolve() for p in (SOURCE,PAIRED,ROOT)})==3
    assert read(SOURCE/'complete.json')['points']==30 and read(PAIRED/'complete.json')['points']==10
    setup()
    log('ready',torch.cuda.get_device_name(),guard())
    run()
    save('complete.json',dict(points=10,used=guard(),peak=torch.cuda.max_memory_allocated()))
    log('complete')
