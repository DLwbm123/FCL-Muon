"""Read-only endpoint reconstruction. No optimization, backward or training fallback."""
import copy
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as fn

import main as previous
import run as replay
from compare import regression
from score import install
from design import ARMS, four_cells
from safety import guard, ROOT
from heads import export

SOURCE=Path(os.environ['ENDPOINTS']).resolve()
assert SOURCE!=ROOT and Path(previous.__file__).resolve().parent==SOURCE
assert Path(replay.__file__).resolve().parent==Path(os.environ['ROUND_ARCHIVE']).resolve()
log=replay.log
TARGETS=(2,5,10)
SIZES={2:(543,716),5:(2498,620),10:(5529,471)}


class ReadOnly(previous.Capture):
    def forbidden(self,*args,**kwargs):
        raise RuntimeError('This experiment has no training path')

    step=train_client=adapter_optimizer=backward_loss=local_gram=forbidden


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def rebuild(p,key,history,support,weights):
    record=SOURCE/f'part_{key}.pt'
    # Read directly. Never call the training or recovery entry point.
    saved=torch.load(record,map_location='cpu',weights_only=True)
    assert (saved['seed'],saved['stage'])==tuple(map(int,key.split('_')))
    assert saved['sizes']==list(map(len,support))
    assert p.tokens==[n*p.model.backbone.patch_embed.num_patches for n in saved['sizes']]
    local,fed=saved['local'],saved['fed']
    assert local.shape==(10,24,768,32) and fed.shape==local.shape[1:]
    assert local.dtype==fed.dtype==torch.float32
    assert torch.isfinite(local).all() and torch.isfinite(fed).all()
    reference=torch.zeros_like(fed)
    for d,n in zip(local,saved['sizes'],strict=True):
        for dst,part in zip(reference,d,strict=True):
            dst.add_(part,alpha=n/sum(saved['sizes']))
    assert torch.equal(reference,fed)
    blocks=previous.blocks_for(p,history,local.numpy())
    reg=[regression(weights,D,C) for D,C,H in blocks]
    w=np.stack([v[0] for v in reg]).astype('f').astype(float)
    basis=np.stack([a.A.detach().cpu().double().numpy() for a in p.model.adapters.values()])
    candidates,numerics=four_cells(fed.double().numpy(),w,np.repeat(basis,2,axis=0))
    older=read(SOURCE/f'check_{key}.csv')
    ref,=[r for r in older if r['arm']=='regression']
    ratio_error=abs(float(ref['step_ratio'])-numerics['W_high']['scale'])
    assert ratio_error<=1e-6 and min(v[1] for v in reg)==int(ref['min_rank'])
    for a in ARMS:
        numerics[a].update(ref_scale_error=ratio_error,least_squares_error=max(r[2] for r in reg))
    return candidates,numerics,local.numpy()


def data(p,t,support,val):
    """Load only after all four models are fixed. Keep preprocessed batches on GPU."""
    cut=20*(t-1)
    split=p.manifest['partitions']['test']
    old=[[idx for i in range(t-1) for idx in split[i][k]] for k in range(10)]
    new=split[t-1]
    assert (sum(map(len,old)),sum(map(len,new)))==SIZES[t]
    test_ids=[j for groups in [old,new] for g in groups for j in g]
    assert len(test_ids)==len(set(test_ids))
    assert sorted(test_ids)==[i for i,y in enumerate(p.manifest['labels']['test']) if y<cut+20]
    assert set(idx for g in val for idx in g).isdisjoint(idx for g in support for idx in g)
    cache={}
    for group,sp,sets in [('v',0,val),('old',1,old),('new',1,new)]:
        for k,ids in enumerate(sets):
            assert len(ids)
            batches=[]
            labels=[]
            for x,y in p.loader(p.raw[sp],ids,p.cfg['batch']):
                p.budget()
                labels.append(y)
                batches.append(p.test_tf(x.to(p.device)))
            target=torch.cat(labels).to(p.device)
            assert len(target)==len(ids) and target.min()>=0 and target.max()<cut+20
            assert bool(((target<cut)==(group=='old')).all())
            cache[group,k]=(batches,target)
    return cache


def classify(p,head,unit,old):
    x,y=unit
    _,w,b=head
    cut=len(w)-20
    values=[]
    for batch in x:
        p.budget()
        z=p.model.backbone.forward_features(batch)[:,0]
        values.append(fn.normalize(z,dim=1))
    s=fn.linear(torch.cat(values).double(),w,b)
    pred=s.argmax(1)
    inside,other,ids=(s[:,:cut],s[:,cut:],y) if old else (s[:,cut:],s[:,:cut],y-cut)
    hit=pred==y
    within=inside.argmax(1)==ids
    crossed=(pred>=cut) if old else (pred<cut)
    assert (hit<=within).all() and ((within&~hit)<=crossed).all()
    gap=torch.logsumexp(other,1)-s.gather(1,y[:,None]).squeeze(1)
    loss=torch.logaddexp(gap,torch.zeros_like(gap))
    assert torch.isfinite(s).all() and torch.isfinite(loss).all()
    return dict(n=len(y),loss=float(loss.mean()),hits=int(hit.sum()),within=int(within.sum()),
                cross=int(crossed.sum()),stolen=int((within&~hit).sum())),hit.cpu().numpy()


def prior_rows(key):
    entries=read(SOURCE/f'clients_{key}.csv')
    assert len(entries)==70
    return {(r['arm'],int(r['slot'])):r for r in entries}


def verify(r,ref):
    for k,v in [('n','val'),('hits','hits'),('within','within'),('cross','new_to_old'),('stolen','stolen')]:
        assert r[k]==int(ref[v]),(k,r[k],ref[v])
    error=abs(r['loss']-float(ref['loss']))
    assert error<=1e-7,error
    return error


def paired(res,start,fed):
    cur,h=res
    base,s=start
    _,f=fed
    output=dict(**cur,R=base['loss']-cur['loss'],start_lost=int((s&~h).sum()),
                start_gained=int((~s&h).sum()),kept=int((s&h).sum()),
                fed_lost=int((f&~h).sum()),fed_gained=int((~f&h).sum()))
    assert output['hits']==output['kept']+output['start_gained']
    return output


def trial(p,seed,t,prev,means,history,ref):
    key=f'{seed}_{t:02d}'
    p.model.eval()
    assert all(not b.count_nonzero() for b in p.model.b_parameters())
    support,fit,query,val,weights=replay.groups(p,seed,t)
    head=replay.readout(p,fit,prev,means)
    candidates,checks,local=rebuild(p,key,history,support,weights)
    log('fixed',key,checks['W_high']['scale'],checks['W_high']['cos_FW'])
    old_rows=prior_rows(key)
    guard()
    before=p.accesses['test_loaded']
    cache=data(p,t,support,val)
    assert p.accesses['test_loaded']-before==sum(SIZES[t])
    results={}
    ref_error=0.
    for arm in (*ARMS,'local'):
        guard()
        if arm!='local':
            install(p,candidates[arm])
        for k in range(10):
            if arm=='local':
                install(p,local[k])
            for split in (('v',) if arm=='local' else ('v','old','new')):
                record=classify(p,head,cache[split,k],split=='old')
                results[arm,split,k]=record
            mapping={'start':'start','local':'local','F_low':'fedavg','W_high':'regression'}
            if arm in mapping:
                ref_error=max(ref_error,verify(results[arm,'v',k][0],old_rows[mapping[arm],k]))
        log('hits',key,arm,*[sum(results[arm,g,k][0]['hits'] for k in range(10))
                             for g in (('v',) if arm=='local' else ('v','old','new'))])
    rows=[]
    quality=[]
    for arm in ARMS:
        for k in range(10):
            original=old_rows['fedavg',k]
            assert len(fit[k])==int(original['fit']) and len(query[k])==int(original['query'])
            assert abs(weights[k]-float(original['weight']))<1e-12
            row=dict(seed=seed,stage=t,slot=k,arm=arm,fit=len(fit[k]),query=len(query[k]),
                     weight=weights[k],q_gain=original['q_gain'],tracked=original['tracked'])
            for split in ('v','old','new'):
                metrics=paired(results[arm,split,k],results['start',split,k],results['F_low',split,k])
                row.update({split+'_'+field:value for field,value in metrics.items()})
            start_mask=results['start','v',k][1]
            learned=~start_mask&results['local','v',k][1]
            f=results['F_low','v',k][1]
            h=results[arm,'v',k][1]
            row.update(learned=int(learned.sum()),missing=int((learned&~f).sum()),
                       rescued=int((learned&~f&h).sum()),extra_lost=int((learned&f&~h).sum()),
                       learned_kept=int((learned&h).sum()))
            assert row['learned']==int(original['learned']) and row['missing']==int(original['learn_lost'])
            if arm in ('F_low','W_high'):
                old=old_rows['fedavg' if arm=='F_low' else 'regression',k]
                assert (row['rescued'],row['extra_lost'])==(int(old['learn_rescued']),int(old['learn_extra_lost']))
            rows.append(row)
        quality.append(dict(seed=seed,stage=t,arm=arm,**ref,**checks[arm],ref_loss_max_abs=ref_error,
                            train_steps=0,old_test=SIZES[t][0],new_test=SIZES[t][1],
                            peak_bytes=torch.cuda.max_memory_allocated()))
    export(ROOT/f'check_{key}.csv',quality)
    export(ROOT/f'clients_{key}.csv',rows)
    log('point complete',key,ref_error,guard())


def verify_end(p,state,centers,seed,used):
    """Check original trajectory separately from declared diagnostic test reads."""
    final=torch.load(replay.factor_path(2+seed,10).with_name('latest.pt'),map_location='cpu',
                     mmap=True,weights_only=False)
    assert final['state']['phase']=='complete' and final['config']['seed']==seed
    def abs_err(x,y):
        return float((x.cpu().double()-y.double()).abs().max())
    def rel(x,y):
        return float((x.double()-y.double()).norm()/y.double().norm())
    base=max(abs_err(a.base.weight,final['model'][f'backbone.blocks.{i}.attn.qkv.base.weight'])
             for i,a in p.model.adapters.items())
    hist=max(rel(h,final['state']['history'].raw[i]) for i,h in p.s['history'].raw.items())
    mu=abs_err(centers,final['state']['oat_means'])
    scat=rel(state['scatter'],final['state']['stat_branches']['full']['scatter'])
    assert max(base,hist,mu,scat)<=1e-5
    assert p.accesses['test_loaded']==used and not p.s.get('training_records')
    return dict(seed=seed,qkv_max_abs=base,history_rel=hist,center_max_abs=mu,
                scatter_rel=scat,train_steps=0,**p.accesses)


@torch.no_grad()
def run(seed):
    done=ROOT/f'end_{seed}.csv'
    if done.exists():
        return
    log('opening',seed,guard())
    p,prev,means=replay.load(seed)
    assert isinstance(p,ReadOnly) and not torch.is_grad_enabled()
    history=[previous.first(seed)]
    used=0
    for t in range(2,11):
        guard()
        p.collect_packets=t in TARGETS and not (ROOT/f'clients_{seed}_{t:02d}.csv').exists()
        p.packets,p.ridge,p.tokens={},{},[]
        p.s.update(task=t-1,round=0,phase='task_start',stat_branches={'full':prev},unified_stats=prev)
        replay.reset(seed,t)
        p.initialize_task()
        path=replay.factor_path(2+seed,t)
        receipt=json.loads(path.with_name(f'stage{t:02d}.json').read_text())
        assert receipt['seed']==seed and receipt['task']==t and 'equal' in receipt
        payload=torch.load(path,map_location='cpu',weights_only=True)
        assert payload['task']==t and len(payload['layers'])==len(p.model.adapters)==12
        ref=replay.check_ref(p,payload)
        log('basis',seed,t,ref)
        if p.collect_packets:
            original=p.model
            p.model=copy.deepcopy(original)
            try:
                trial(p,seed,t,prev,means,history,ref)
                used+=sum(SIZES[t])
            finally:
                p.model=original
        prev,means=replay.advance_archive(p,t,payload,prev,means)
        history.append(payload['layers'])
        log('restored',seed,t)
    check=verify_end(p,prev,means,seed,used)
    export(done,[check])
    log('closed',check,guard())


if __name__=='__main__':
    assert __debug__ and tuple(replay.TARGETS)==TARGETS
    replay.Runner=ReadOnly
    locks=replay.exclusive()
    replay.setup()
    for seed in (0,1):
        run(seed)
        torch.cuda.empty_cache()
    log('complete',guard())
