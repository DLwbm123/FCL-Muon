"""Replay the locked carrier, fit both readouts, then open development images."""
import gc
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import linear

import contrast
import target
import geometry
import sequence as sq
from sequence import guard, ROOT, save, log, worker, observe, features, stage, base, setup

ARCHIVE=Path(os.environ['SEQUENCE_ROOT'])
BASIC=('FF','FW')
MODES=('target','source','scaled','perm','within','client','class','class_direct','shuffle')
AUX=('identity','shift','raw','client_direct','shuffled','newmean')
ARMS=[k+s for k in BASIC for s in ('','_cell',*('_'+q for q in MODES+AUX))]
CHECK=('FF','FW','FF_cell','FW_cell','FW_raw','FW_identity','FW_newmean','FW_shift','FW_shuffled')


def read(p):
    return json.loads(p.read_text())


def endpoints(seed,t,train,inputs):
    name=f'cache_{seed}_{t}'
    audit=read(ARCHIVE/(name+'.json'))
    assert audit['sizes']==list(map(len,train))
    assert audit['visits']==25*sum(audit['sizes']) and len(audit['rounds'])==5
    assert audit['perm']==base.permutations(seed,t) and max(audit['errors'].values())<=1e-5
    with np.load(ARCHIVE/(name+'.npz'),allow_pickle=False) as f:
        assert np.array_equal(f['A'],inputs[2])
        if t==1:
            return {'FF':f['f'].astype(np.float32)}
        arms,geo=geometry.construct(f['f'],f['residuals'],f['shuffled'],f['A'])
        assert max(geo['fp32_errors'].values())<=1e-5
        return {k:arms[k].astype(np.float32) for k in BASIC}


def estimate(p,seed,t,P,pre,state,mu,prev_head,arms):
    diag,heads,models={},{},{}
    old=tuple(x.detach().cpu().double().numpy() for x in prev_head) if t>1 else None
    for k,B in arms.items():
        guard()
        h,updated,centers,within,mapping,post=sq.head(p,t,P,pre,state,mu,B)
        heads[k]=h
        if k=='FF':
            common=(updated,centers)
        if t==1:
            continue
        nold=len(mu)
        q=202612310+100*seed+t
        a0=mu.cpu().double().numpy()
        a1=centers[:nold].cpu().double().numpy()
        original,_=contrast.fit(pre,post,old,a0,a1,202612301+100*seed+t-1,controls=True)
        params,audit=target.fit(pre,post,old,a0,a1,state['scatter'].cpu().double().numpy(),
                                int(state['counts'].sum()),q)
        assert set(params)==set(MODES)
        params.update({z:original['client' if z=='client_direct' else z] for z in AUX})
        params['cell']=original['cell']
        models[k]=old,params
        audit['direct_error']=float(np.linalg.norm(params['source'][0]-params['cell'][0])/
                                    max(1.,np.linalg.norm(params['cell'][0])))
        assert np.isfinite(audit['direct_error'])
        if audit['rank']==audit['dim']:
            assert audit['direct_error']<=2e-4
        diag[k]=audit
    return common,heads,models,diag


def risk(part,truth,nold):
    r=contrast.centered(part[:len(truth),:nold])
    return float(np.square(r-truth).sum())


@torch.no_grad()
def predict(p,t,arms,heads,models,ids,reference):
    labels=np.asarray([p.manifest['labels']['train'][i] for i in ids])
    scores,stats={},{}
    nold=20*(t-1)
    n=int((labels<nold).sum())
    if t>1:
        assert reference.shape==(n,nold)
    for k,B in arms.items():
        guard()
        stage.install(p,B)
        with observe(p.model):
            x,y=features(p,0,ids)
            assert np.array_equal(y.numpy(),labels)
            s=linear(x.cuda().float(),*heads[k]).cpu().numpy()
        scores[k]=s
        if not nold:
            return {a:s for a in ARMS},labels,stats
        old,params=models[k]
        z=contrast.logits(old,x)
        native=s.argmax(1)
        new_group=native>=nold
        denom=risk(z,reference,nold)
        assert denom>0
        for q,model in params.items():
            key=k+'_'+q
            adjusted=contrast.transform(z,model)
            scores[key]=contrast.combine(s,adjusted)
            pred=scores[key].argmax(1)
            assert np.array_equal(pred>=nold,new_group)
            assert np.array_equal(pred[new_group],native[new_group])
            stats[key]=dict(error=risk(adjusted,reference,nold),uncorrected=denom)
    for k in BASIC:
        peer=scores[k+'_cell'].argmax(1)[:n]
        truth=labels[:n]
        first=reference.argmax(1)
        orig=first==truth
        for q in ('cell',*MODES,*AUX):
            key=k+'_'+q
            pred=scores[key].argmax(1)[:n]
            won=(pred==truth)&(peer!=truth)
            ceded=(pred!=truth)&(peer==truth)
            stats[key].update(win=int(won.sum()),loss=int(ceded.sum()),
                              win_kept=int((won&orig).sum()),loss_kept=int((ceded&orig).sum()),
                              flip=int((pred!=peer).sum()))
    return scores,labels,stats


def trial(i):
    final=f'end_{i}.json'
    if (ROOT/final).is_file():
        assert all((ROOT/f'point_{i}_{t}.json').exists() for t in range(1,11))
        return
    p=sq.load(i)
    state,mu,h0=None,None,None
    history={}
    train,dev=set(),[]
    reference=None
    for t in range(1,11):
        guard()
        tm=time.monotonic()
        worker.PIXELS.clear()
        P,V=sq.partition(p,i,t)
        train.update(sum(P,[]))
        dev.extend(sum(V,[]))
        assert not train.intersection(dev) and len(set(dev))==len(dev)
        assert len(train)+len(dev)==sum(len(p.ids('train',j)) for j in range(t))
        log('begin',i,t,len(train),len(dev),guard())
        inputs,pre=sq.initialize(p,i,t,P)
        arms=endpoints(i,t,P,inputs)
        (nxt,centers),heads,models,info=estimate(p,i,t,P,pre,state,mu,h0,arms)
        assert int(nxt['counts'].sum())==len(train) and p.accesses['test_loaded']==0
        log('learned',i,t,guard())
        scores,y,diagnostics=predict(p,t,arms,heads,models,dev,reference)
        assert set(scores)==set(ARMS)
        reference=contrast.centered(scores['FF'])
        last=history
        history,rows=sq.summarize(scores,y,20*(t-1),last)
        for a,entry in diagnostics.items():
            peer=a.split('_')[0]+'_cell'
            pair=last[peer]&last[a]
            entry.update(joint=int(pair.sum()),joint_a=int((pair&history[a][:len(pair)]).sum()),
                         joint_b=int((pair&history[peer][:len(pair)]).sum()))
        del scores,y
        assert p.accesses['test_loaded']==0
        state,mu,h0=nxt,centers,heads['FF']
        sq.commit(p,t,arms['FF'],state,mu)
        name=f'point_{i}_{t}.json'
        saved=read(ARCHIVE/name)
        assert saved['task']==t and saved['seed']==i
        assert saved['train_total']==len(train) and saved['dev_total']==len(dev)
        assert saved['rrs_bytes']==p.sent and saved['verified'] and not saved['test_loaded']
        for a in CHECK:
            assert rows[a]==saved['rows'][a],(i,t,a,'reference mismatch')
        doc=dict(seed=i,task=t,train_total=len(train),dev_total=len(dev),test_loaded=0,
                 fit=info,risk=diagnostics,rows=rows,verified=True,steps=0)
        if (ROOT/name).exists():
            assert read(ROOT/name)==doc
        else:
            save(name,doc)
        log('point',i,t,[(k,rows[k]['hits']) for k in ('FF','FF_target','FW','FW_cell','FW_target')],
            round(time.monotonic()-tm),guard())
        del models,heads,inputs,pre,arms
        gc.collect()
    assert len(train)+len(dev)==24000 and p.s['history'].committed==set(range(10))
    save(final,dict(seed=i,train=len(train),dev=len(dev),test_loaded=0,
                    committed=sorted(p.s['history'].committed)))
    log('verified',i,guard())


if __name__=='__main__':
    assert torch.cuda.device_count()==1 and ARCHIVE.resolve()!=ROOT.resolve()
    assert read(ARCHIVE/'complete.json')['points']==30
    setup()
    log('ready',torch.cuda.get_device_name(),guard())
    for i in (0,1,2):
        trial(i)
        gc.collect()
    save('complete.json',dict(points=30,used=guard(),peak=torch.cuda.max_memory_allocated()))
    log('complete')
