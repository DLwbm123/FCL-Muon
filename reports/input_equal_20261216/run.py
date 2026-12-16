"""Stage one measures all candidate steps. Stage two requires a complete passed gate."""
import copy
import gc
import os
import time

import torch
import worker
from engine import (STAGES, SEEDS, load, factor, recover, reset, fork, split, moments,
                    holdout, read, dump, log, check_ref, advance_archive, verify_end)
from steps import ARMS, numerical_check
from limits import ROOT, guard


def gate():
    rows = []
    for seed in SEEDS:
        assert (ROOT/f'end_1_{seed}.csv').exists()
        for t in STAGES:
            assert recover(seed,t,'E') is not None
            stats = read(ROOT/f'steps_{seed}_{t}_E.csv')
            for a in ARMS:
                x = [r for r in stats if r['arm']==a]
                assert len(x)==10
                def total(k):
                    return sum(float(r[k]) for r in x)
                fit, val = total('fit_loss'),total('val_loss')
                if a=='E':
                    ref = fit,val
                rows.append(dict(seed=seed,stage=t,arm=a,steps=int(total('steps')),
                                 fit_loss=fit,val_loss=val,fit_reduction=1-fit/ref[0],
                                 val_reduction=1-val/ref[1],
                                 angle_deg=total('angle_sum_deg')/total('nonzero')))
    dump(ROOT/'SHADOW_STAGE.csv',rows)
    values = [r['val_reduction'] for r in rows if r['arm']=='W']
    assert len(values)==9
    mean = sum(values)/len(values)
    wins = sum(v>0 for v in values)
    passed = mean>0 and wins>=5
    log('first gate',mean,wins,passed)
    return passed


def point(p,seed,t,state,mu,phase):
    s,v = split(p,t)
    modes = ('E',) if phase==1 else ARMS[1:]
    moments(p,seed,t)
    if phase==1:
        p.validation = holdout(p,v)
    anchor = p.model
    for mode in modes:
        guard()
        if recover(seed,t,mode) is not None:
            log('reuse',seed,t,mode)
            continue
        p.s.update(round=0,phase='round_start')
        log('fork',seed,t,mode,'sizes',sum(map(len,s)),sum(map(len,v)))
        p.model = copy.deepcopy(anchor)
        try:
            fork(p,seed,t,s,v,mode)
        finally:
            p.model = anchor
    if phase==2:
        from assess import evaluate
        evaluate(p,seed,t,s,v,state,mu)
    p.logs = []
    p.metrics = p.validation = None


def run(seed,phase):
    done = ROOT/f'end_{phase}_{seed}.csv'
    if done.exists():
        assert len(read(done))==1
        return
    log('loading',phase,seed,guard())
    p,state,mu = load(seed)
    if phase==2:
        from assess import enable_lossless_cache
        enable_lossless_cache(p)
    bases = []
    for t in range(2,11):
        start = time.monotonic()
        guard()
        p.keep,p.tokens,p.packets = t in STAGES,[],{}
        p.s.update(task=t-1,round=0,phase='task_start',stat_branches={'full':state},
                   unified_stats=state)
        reset(seed,t)
        p.initialize_task()
        path = factor(seed,t)
        payload = torch.load(path,map_location='cpu',weights_only=True)
        assert payload['task']==t and len(payload['layers'])==12
        ref = check_ref(p,payload)
        bases.append(dict(phase=phase,seed=seed,stage=t,**ref))
        log('basis',seed,t,ref)
        if p.keep:
            point(p,seed,t,state,mu,phase)
        state,mu = advance_archive(p,t,payload,state,mu)
        log('restored',seed,t,'seconds',round(time.monotonic()-start,1),guard())
    check = verify_end(p,state,mu,seed)
    if phase==1:
        assert p.accesses['test_loaded']==0
    else:
        # Test passes are made once for each complete fork. On recovery, don't
        # repeat already recorded evaluations.
        assert p.accesses['test_loaded']<=len(ARMS)*sum(len(p.ids('test',j)) for t in STAGES for j in range(t))
    dump(ROOT/f'restore_{phase}_{seed}.csv',bases)
    dump(done,[dict(phase=phase,**check)])
    log('closed',phase,seed,check,guard())


if __name__=='__main__':
    assert __debug__ and torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['CUDA_VISIBLE_DEVICES'][4:].lower()
    worker.setup()
    phase = 2 if (ROOT/'continue.flag').exists() else 1
    assert phase==1 or gate()
    log('phase',phase,'tall SVD comparison',numerical_check())
    for seed in SEEDS:
        # The paired replication (seed 2) uses stage/basis/arm, earlier
        # receipts use task and a nested equal record. Validate both layouts.
        key = ('ir','rrs',seed,'equal')
        worker.check_source(key,worker.selected(key))
        run(seed,phase)
        gc.collect()
        torch.cuda.empty_cache()
    if phase==1:
        gate()
    log('done',phase,'peak',torch.cuda.max_memory_allocated(),guard())
