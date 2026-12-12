"""Restore the merged first encoder, then install each archived task's real factors."""
import fcntl
import json
import os
from pathlib import Path
import time

import torch

from fcl.adapter_factors import install_factors
from research.stat_ablation.oat_oracle import accuracy, train_features, test_features
from research.stat_ablation.oat_replay import packed
from research.stat_ablation.runtime import setup, build
from heads import score, export, archived, classifiers
from measure import advance
from safety import ROOT, guard

PLAN = {2: ('ir',0,'equal'), 3: ('ir',1,'equal'), 4: ('ir',2,'equal'),
        5: ('cifar',1,'equal'), 6: ('ir',2,'adamw'), 7: ('cifar',1,'adamw')}


def origin(dataset,seed):
    return Path(os.environ['REF1' if dataset=='cifar' else f'BASE{seed}'])


def factor_path(index,t):
    if index in (5,7):
        lane = int(index==7)
        root = os.environ['SOURCE_ARCHIVE' if t<=(8 if lane else 9) else 'PREVIOUS']
        store = Path(root)/str(lane)
    else:
        store = Path(os.environ[f'PATH{index}'])
    return store/f'factors_{t:02d}.pt'


def check_paths():
    for i,(data,seed,arm) in PLAN.items():
        source = origin(data,seed)
        assert (source/'src/runs/rrs_shared/T1.pt').is_file()
        for t in range(1,11):
            control = archived(data,seed,arm,t)
            if t==1:
                continue
            path = factor_path(i,t)
            receipt = json.loads(path.with_name(f'stage{t:02d}.json').read_text())
            assert receipt['seed']==seed
            if i in (2,3):
                c = receipt[arm]
                assert receipt['task']==t
            else:
                assert receipt['stage']==t and receipt['arm']==arm
                c = receipt['counts']
            assert all(c[k]==n for k,n in control.items()), (i,t)
            payload = torch.load(path, map_location='cpu',mmap=True,weights_only=True)
            assert payload['task']==t and len(payload['layers'])==12
        print('verified archives',i)


def initial_rows(cp,state,data,seed,arm,cpt):
    c = archived(data,seed,arm,1)
    cm = torch.tensor(cp['state']['stages'][0]['branch_readouts']['full']['confusion'])
    assert all(c[k]==v for k,v in accuracy(cm,cpt).items())
    _,radius = classifiers(state['means'],state)
    return [dict(dataset=data,seed=seed,arm=arm,stage=1,head=h,**c,new_within_hits=c['hits'],
                 old_gain=0,old_loss=0,new_gain=0,new_loss=0,old_radius=None,
                 new_radius=float(radius.mean()),device='archive') for h in ('lda','angle')]


@torch.no_grad()
def replay(index):
    data,seed,arm = PLAN[index]
    source = origin(data,seed)
    os.environ.update(STUDY_ROOT=str(source),TORCH_HOME=str(source/'cache'))
    clock = json.loads((ROOT/'clock.json').read_text())
    clock['deadline'] -= 180
    p = build(clock)
    cpt = p.cfg['cpt']
    assert p.cfg['seed']==seed and p.cfg['rank']==32 and p.cfg['alpha']==.05
    assert p.cfg['route']['mode']=='rrs' and p.cfg['clients']==10 and p.cfg['head_rank']==64
    p.out = ROOT
    os.environ['STUDY_ROOT'] = str(ROOT)
    cp = torch.load(source/'src/runs/rrs_shared/T1.pt',map_location='cpu',weights_only=False)
    assert cp['identity']==p.identity and cp['config']==p.cfg
    assert cp['state']['merges']==[0] and cp['state']['task']==1
    p.model.add_head(cpt)
    p.model.load_state_dict(cp['model'],strict=True)
    for k,a in p.model.adapters.items():
        a.merged = cp['merged_flags'][k]
        assert a.merged
    p.model.eval()
    prev = cp['state']['stat_branches']['full']
    means = prev['means']
    rows = initial_rows(cp,prev,data,seed,arm,cpt)
    del cp
    for task in range(2,11):
        guard()
        start = time.time()
        p.budget()
        pre = train_features(p,task)
        payload = torch.load(factor_path(index,task),map_location='cpu',weights_only=True)
        install_factors(p.model,payload,task)
        post = train_features(p,task)
        packets = packed(p,pre,post,task)
        prev,means = advance(packets,pre,post,prev,means,cpt)
        assert int(prev['counts'].sum())==sum(len(p.ids('train',j)) for j in range(task))
        z,y = test_features(p,task)
        rows.extend(score(z,y,means,prev,data,seed,arm,task,'cuda'))
        for a in p.model.adapters.values():
            a.merge()
        export(ROOT/f'prefix_{index}.csv',rows)
        print('verified stage',index,task,round(time.time()-start,3),time.time())
    assert p.accesses['train_loaded']==2*sum(len(p.ids('train',j)) for j in range(1,10))
    assert p.accesses['test_loaded']==sum(r['samples'] for r in rows[2::2])
    assert len(rows)==20
    os.replace(ROOT/f'prefix_{index}.csv',ROOT/f'table_{index}.csv')
    print('verified trajectory',index,p.accesses,guard())


def exclusive():
    # The first queue keeps this lock throughout its run. A shared flock is
    # sufficient to block its exclusive restart for the duration of replay.
    handles = [(Path(os.environ['PREVIOUS'])/'queue.lock').open('r'), (ROOT/'device.lock').open('a')]
    for h,mode in zip(handles,(fcntl.LOCK_SH,fcntl.LOCK_EX)):
        fcntl.flock(h,mode|fcntl.LOCK_NB)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='7' and torch.cuda.device_count()==1
    return handles


if __name__=='__main__':
    locks = exclusive()
    setup()
    check_paths()
    for i in PLAN:
        if (ROOT/f'table_{i}.csv').exists():
            continue
        print('start',i,time.time(),guard())
        replay(i)
        torch.cuda.empty_cache()
    print('complete',time.time(),guard())
