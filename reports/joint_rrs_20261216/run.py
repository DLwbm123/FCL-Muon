"""Nine fixed first-round starts, untouched shared archive and independently locked branches."""
import gc
import os
import time
import torch
import numpy as np
import engine
import worker
from limits import ROOT,guard
from engine import (SEEDS,STAGES,log,dump,read,split,reset,factor,check_ref,advance_archive,verify_end)
from assess import enable_lossless_cache
from choice import choose
from trainer import Study,CONTROL,NEW,fit
from evaluate import evaluate
from steps import numerical_check


def run(seed):
    done = ROOT/f'end_{seed}.csv'
    if done.exists():
        assert len(read(done))==1
        return
    log('loading',seed,guard())
    engine.Runner = Study
    p,state,mu = engine.load(seed)
    enable_lossless_cache(p)
    refs = []
    for t in range(2,11):
        start = time.monotonic()
        guard()
        p.keep = t in STAGES and not (ROOT/f'sides_{seed}_{t}.csv').exists()
        p.jitters,p.tokens,p.packets = {},[],{}
        p.s.update(task=t-1,round=0,phase='task_start',stat_branches={'full':state},unified_stats=state)
        reset(seed,t)
        p.initialize_task()
        path = factor(seed,t)
        payload = torch.load(path,map_location='cpu',weights_only=True)
        assert payload['task']==t and len(payload['layers'])==12 and len(p.jitters)==12
        ref = check_ref(p,payload)
        refs.append(dict(seed=seed,stage=t,**ref))
        log('basis',seed,t,ref)
        if p.keep:
            s,v = split(p,t)
            train_before = p.accesses['train_loaded']
            dispatch,moments,rows = choose(p,s,seed,t)
            assert p.accesses['train_loaded']-train_before==sum(map(len,s))
            assert len(rows)==36 and all(np.isfinite(row['client_drop']) for row in rows)
            report = ROOT/f'cert_{seed}_{t}.csv'
            if report.exists():
                old = read(report)
                assert all(abs(float(x['displacement'])-y['displacement'])<1.e-9
                           for x,y in zip(old,rows,strict=True))
            dump(report,rows)
            log('selection',seed,t,[(a,sum(r['choice']=='accepted' for r in rows if r['arm']==a),
                                   sum(r['client_drop'] for r in rows if r['arm']==a)) for a in 'JK'])
            fit(p,seed,t,s,dispatch,moments)
            evaluate(p,seed,t,s,v,state,mu)
            del dispatch,moments
        state,mu = advance_archive(p,t,payload,state,mu)
        log('restored',seed,t,'seconds',round(time.monotonic()-start,1),guard())
    check = verify_end(p,state,mu,seed)
    assert p.accesses['test_loaded']<=len(NEW)*sum(len(p.ids('test',j)) for t in STAGES for j in range(t))
    assert all(len(read(ROOT/f'sides_{seed}_{t}.csv'))==7 for t in STAGES)
    dump(ROOT/f'ref_{seed}.csv',refs)
    dump(done,[check])
    log('closed',seed,check,guard())


if __name__=='__main__':
    assert __debug__ and torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['CUDA_VISIBLE_DEVICES'][4:].lower()
    worker.setup()
    np.seterr(divide='raise',over='raise',invalid='raise')
    log('tall comparison',numerical_check())
    for seed in SEEDS:
        key = ('ir','rrs',seed,'equal')
        worker.check_source(key,worker.selected(key))
        assert (CONTROL/f'end_2_{seed}.csv').is_file()
        run(seed)
        gc.collect()
        torch.cuda.empty_cache()
    log('complete',guard())
