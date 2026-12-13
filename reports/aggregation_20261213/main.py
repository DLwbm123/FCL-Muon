"""One real training round per start. Every candidate uses identical local endpoints.

The frozen one_round_20261213 directory is the first external entry on PYTHONPATH.
"""
import copy
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

if not os.environ.get('ROUND_ARCHIVE'):
    sys.path.insert(1,str(Path(__file__).resolve().parent.parent/'one_round_20261213'))
import run as prior
from run import (load, log, reset, groups, train, check_ref, advance_archive, verify_end,
                 setup, selfcheck, rng_state, exclusive, origin, factor_path, export,
                 readout, ROOT, guard, TARGETS)
from compare import ARMS, solve, assess
from score import install, validation, transitions


class Capture(prior.Runner):
    def aggregate_rrs_client(self,totals,statistics,client):
        if self.collect_packets:
            n = len(self.ids('train',self.s['task'],client))
            m = n*self.model.backbone.patch_embed.num_patches
            assert all(a.tokens==m for a in self.model.adapters.values())
            self.tokens.append(m)
        return super().aggregate_rrs_client(totals,statistics,client)

    def local_gram(self,k):
        # The previous pilot calls this hook immediately before resetting B.
        assert self.s['round']==0 and len(self.locals)==k
        self.locals.append(torch.stack([b.detach() for b in self.model.b_parameters()]).cpu())
        return super().local_gram(k)


def first(seed):
    path = origin('ir',seed)/'src/runs/rrs_shared/factors_01.pt'
    payload = torch.load(path,weights_only=True,map_location='cpu')
    assert payload['task']==1 and len(payload['layers'])==12
    return payload['layers']


def blocks_for(p,history,local):
    assert len(history)==p.s['task']
    inputs=[]
    for i,(name,a) in enumerate(p.model.adapters.items()):
        raw = np.stack(p.packets.pop(name))
        assert raw.shape==(10,768,768) and np.allclose(raw.sum(0),p.s['pending'][name].numpy(),atol=1e-9)
        basis = a.A.detach().cpu().double().numpy()
        moments = (basis@raw@basis.T)/np.asarray(p.tokens)[:,None,None]
        moments = .5*(moments+moments.swapaxes(1,2))
        for j in range(2):
            memory = np.concatenate([h[name][j+1].numpy() for h in history],axis=1)
            assert memory.shape==(768,32*len(history))
            inputs.append((local[:,2*i+j].astype(float),moments,memory.astype(float)))
    return inputs


def references(seed,t):
    with (ROOT/'reference.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['arm']=='rrs' and
                (int(r['seed']),int(r['stage']))==(seed,t)]
    assert sorted(int(r['slot']) for r in rows)==list(range(10))
    return sorted(rows,key=lambda r:int(r['slot']))


def endpoints(p,seed,t,support,head,rng,path):
    sizes = list(map(len,support))
    table = references(seed,t)
    assert p.tokens==[n*p.model.backbone.patch_embed.num_patches for n in sizes]
    assert all(not b.count_nonzero() for b in p.model.b_parameters())
    if not path.exists():
        guard()
        log('training', seed, t)
        p.locals=[]
        records,stats,_ = train(p,support,head,rng)
        y = dict(seed=seed,stage=t,sizes=sizes,stats=stats,
                 local=torch.stack(p.locals),fed=torch.stack([v.detach().cpu() for v in p.model.b_parameters()]))
        p.locals.clear()
        tmp = path.with_suffix('.tmp')
        torch.save(y,tmp)
        os.replace(tmp,path)
    else:
        y = torch.load(path,map_location='cpu',weights_only=True)
        assert (y['seed'],y['stage'],y['sizes'])==(seed,t,sizes)
        log('reuse endpoints',seed,t)
    local,fed = y['local'],y['fed']
    assert local.shape==(10,24,768,32) and fed.shape==local.shape[1:]
    assert torch.isfinite(local).all() and torch.isfinite(fed).all()
    assert local.dtype==fed.dtype==torch.float32
    check = torch.zeros_like(fed)
    for d,n,r in zip(local,sizes,table,strict=True):
        assert n==int(r['fit'])+int(r['query']) and int(r['visits'])==n*5
        for b,part in zip(check,d,strict=True):
            b.add_(part,alpha=n/sum(sizes))
    assert torch.equal(fed,check)
    assert y['stats']['n']==sum(int(r['steps']) for r in table)
    log('endpoints ready',seed,t,y['stats']['n'],guard())
    return local.numpy(),fed.double().numpy(),y['stats'],table


def trial(p,seed,t,prev,means,ref,history):
    name = f'{seed}_{t:02d}'
    key = dict(seed=seed,stage=t)
    support,fit,query,val,weights = groups(p,seed,t)
    original_head = p.model.rows[-1].detach().clone()
    reset(seed,t)
    start_rng = rng_state()
    head = readout(p,fit,prev,means)
    local,fed,stats,table = endpoints(p,seed,t,support,original_head,start_rng,ROOT/f'part_{name}.pt')
    blocks = blocks_for(p,history,local)
    p.model.eval()
    assert not p.model.training and p.accesses['test_loaded']==0
    zero = np.zeros_like(fed)
    qgain = np.zeros(10)
    for update,sign in [(zero,1.),(fed,-1.)]:
        install(p,update)
        qgain += sign*np.array([validation(p,ids,head)[0]['loss'] for ids in query])
    # Q can identify a fixed client for reporting. Neither Q losses nor V enter solve.
    log('solving',name,'tracked',int(qgain.argmin()))
    candidates,cert = solve(blocks,weights,fed,guard)
    assert np.array_equal(candidates['fedavg'],fed)
    fit_errors,fit_result = assess(blocks,weights,candidates)
    log('locked',name,{a:r['status'] for a,r in cert.items()})
    guard()
    scores = {a:[] for a in ('start','local',*ARMS)}
    for arm in scores:
        if arm!='local':
            install(p,zero if arm=='start' else candidates[arm])
        for k,ids in enumerate(val):
            if arm=='local':
                install(p,local[k])
            scores[arm].append(validation(p,ids,head,capture=(arm=='start')))
        log('measured',name,arm,'hits',sum(v[0]['hits'] for v in scores[arm]),
            'weighted loss',float(weights@[v[0]['loss'] for v in scores[arm]]))
    val_moments = np.stack([v[2] for v in scores['start']])
    assert val_moments.shape==(10,12,32,32)
    independent = [(d,val_moments[:,i//2],m) for i,(d,c,m) in enumerate(blocks)]
    val_errors,val_result = assess(independent,weights,candidates)
    client_rows=[]
    check_rows=[]
    biggest = 0.
    for k,r in enumerate(table):
        common = dict(**key,slot=k,fit=len(fit[k]),query=len(query[k]),val=len(val[k]),
                      weight=weights[k],visits=len(support[k])*5,steps=int(r['steps']),
                      tokens=p.tokens[k],q_gain=qgain[k],tracked=int(k==qgain.argmin()))
        for f in ('fit','query','val','visits'):
            assert int(r[f])==common[f]
        assert abs(float(r['weight'])-weights[k])<1e-12
        for arm,tag in (('start','before'),('fedavg','round')):
            obs = scores[arm][k][0]
            for f in ('hits','within','new_to_old'):
                assert obs[f]==int(r[tag+'_'+f]), (name,k,arm,f,obs[f],r[tag+'_'+f])
            biggest=max(biggest,abs(float(r[tag+'_loss'])-obs['loss']))
        assert biggest<=1e-7, (name,k,biggest)
        for arm in scores:
            metrics,flags,_ = scores[arm][k]
            pair = transitions(*(scores[tag][k][1] for tag in ('start','local','fedavg')),flags)
            row = dict(**common,arm=arm,**metrics,**pair,
                       R=scores['start'][k][0]['loss']-metrics['loss'],
                       vs_fed=scores['fedavg'][k][0]['loss']-metrics['loss'],
                       vs_local=scores['local'][k][0]['loss']-metrics['loss'])
            for metric,errors in (('fit',fit_errors),('val',val_errors)):
                row['error_'+metric] = errors[arm][k] if arm in ARMS else None
                row['gain_'+metric] = errors['fedavg'][k]-errors[arm][k] if arm in ARMS else None
            row['dual']=cert[arm]['dual'][k] if arm in ARMS else None
            client_rows.append(row)
    assert p.accesses['test_loaded']==0
    for arm in ARMS:
        fields = {k:v for k,v in cert[arm].items() if k!='dual'}
        for tag,result in (('train',fit_result),('valid',val_result)):
            fields.update({tag+'_'+k:v for k,v in result[arm].items()})
        check_rows.append(dict(**key,arm=arm,**ref,**stats,**fields,visits=sum(map(len,support))*5,
            test_images=p.accesses['test_loaded'],archive_loss_max_abs=biggest,
            peak_allocated=torch.cuda.max_memory_allocated()))
    export(ROOT/f'check_{name}.csv',check_rows)
    export(ROOT/f'clients_{name}.csv',client_rows)
    log('point complete',name,'bytes',guard())


def run(seed):
    done = ROOT/f'end_{seed}.csv'
    if done.exists():
        return
    log('opening',seed,guard())
    p,prev,means = load(seed)
    assert isinstance(p,Capture)
    history=[first(seed)]
    for t in range(2,11):
        guard()
        p.collect_packets=t in TARGETS and not (ROOT/f'clients_{seed}_{t:02d}.csv').exists()
        p.packets,p.ridge,p.tokens = {},{},[]
        p.s.update(task=t-1,round=0,phase='task_start',stat_branches={'full':prev},unified_stats=prev)
        reset(seed,t)
        p.initialize_task()
        path=factor_path(2+seed,t)
        receipt=json.loads(path.with_name(f'stage{t:02d}.json').read_text())
        assert receipt['seed']==seed and receipt['task']==t and 'equal' in receipt
        payload=torch.load(path,map_location='cpu',weights_only=True)
        assert payload['task']==t and len(payload['layers'])==len(p.model.adapters)==12
        ref=check_ref(p,payload)
        log('basis',seed,t,ref)
        if p.collect_packets:
            anchor=p.model
            p.model=copy.deepcopy(anchor)
            try:
                trial(p,seed,t,prev,means,ref,history)
            finally:
                p.model=anchor
        prev,means=advance_archive(p,t,payload,prev,means)
        history.append(payload['layers'])
        log('restored',seed,t)
    check=verify_end(p,prev,means,seed)
    export(done,[check])
    log('closed',check,guard())


if __name__=='__main__':
    assert __debug__ and tuple(TARGETS)==(2,5,10)
    prior.Runner=Capture
    locks=exclusive()
    setup()
    selfcheck()
    for seed in (0,1):
        run(seed)
        torch.cuda.empty_cache()
    log('complete',guard())
