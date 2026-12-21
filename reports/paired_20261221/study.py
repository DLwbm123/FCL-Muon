"""Common runtime for the two predeclared trajectories. The reference is read-only."""
import csv
import json
import math
import os
import time
from pathlib import Path

import torch
from fcl.checkpoint import restore_rng
from research.stat_ablation.runtime import build, setup
from research.stat_ablation.oat_oracle import accuracy
from reports.adamw_equal_spectrum_20261207.run import Pilot, selfcheck
from safety import ROOT, guard

SOURCE = Path(os.environ['BASE0'])
REFERENCE = Path(os.environ['PATH2'])
ARM = ('D','M')[int(os.environ['INDEX'])]
OUT = ROOT / os.environ['INDEX']
COUNT = ('samples','hits','old_n','old_hits','new_n','new_hits','old_within_hits',
         'new_within_hits','old_to_new','new_to_old','centered_hits')


def log(*args):
    print(time.strftime('%FT%TZ',time.gmtime()), *args, flush=True)


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def emit(path, rows):
    assert rows and all(tuple(r)==tuple(rows[0]) for r in rows)
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    os.replace(temp, path)


def reference():
    first = {int(r['stage']):r for r in table(ROOT/'control.csv')
             if r['basis']=='rrs' and r['arm']=='equal' and r['seed']=='0'}
    more = {int(r['stage']):r for r in table(ROOT/'prior.csv')
            if r['arm']=='F' and r['seed']=='0'}
    assert set(first)==set(more)==set(range(1,11))
    for t,r in first.items():
        for k in COUNT:
            if k in r:
                assert int(r[k])==int(more[t][k])
            else:
                r[k]=more[t][k]
        if t>1:
            v=json.loads((REFERENCE/f'stage{t:02}.json').read_text())
            assert v['seed']==0 and v['task']==t
            assert all(int(r[k])==a for k,a in v['equal'].items())
            assert (REFERENCE/f'factors_{t:02}.pt').is_file()
    assert (int(first[1]['hits']),int(first[1]['samples']))==(514,543)
    return first


def init(cls=Pilot, training=False):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    setup()
    assert torch.cuda.device_count()==1 and 'PRO 5000' in torch.cuda.get_device_name(0)
    actual=getattr(torch.cuda.get_device_properties(0),'uuid',None)
    if actual is not None:
        assert str(actual).lower().removeprefix('gpu-')==os.environ['DEVICE_UUID'].lower().removeprefix('gpu-')
    selfcheck()
    OUT.mkdir(exist_ok=True)
    os.environ['STUDY_ROOT']=str(SOURCE)
    clock=json.loads((ROOT/'clock.json').read_text())
    p=build(clock,pilot_class=cls)
    p.out=OUT
    os.environ['STUDY_ROOT']=str(OUT)
    cfg=p.cfg
    assert cfg['seed']==0 and cfg['dataset']=='seq-imagenetr' and cfg['alpha']==.05
    assert cfg['rrs_compression']['mode']=='lowrank_diag' and cfg['rrs_compression']['rank']==64
    assert cfg['route']['mode']=='rrs' and cfg['route']['optimizer']=='adamw'
    assert cfg['route']['split_seed']==76103 and cfg['task_end_statistics']
    assert not cfg['retain_task_checkpoints'] and not {'server_round2','server_ssb'}.intersection(cfg)
    assert [cfg[k] for k in ('tasks','cpt','clients','epochs','rounds','rank','batch','lr','head_rank')]==[10,20,10,5,5,32,16,.0002,64]
    original=dict(p.identity)
    p.identity['method']='continuous_20261221_'+ARM
    if training and (OUT/'latest.pt').exists():
        p.restore()
        log('reloaded',ARM,p.s['task'],p.s['round'],p.s['phase'])
        return p
    ck=torch.load(SOURCE/'src/runs/rrs_shared/T1.pt',weights_only=False,map_location='cpu')
    assert ck['config']==cfg and ck['identity']==original
    p.model.add_head(20)
    p.model.load_state_dict(ck['model'],strict=True)
    for key,a in p.model.adapters.items():
        a.merged=ck['merged_flags'][key]
        assert a.merged
    p.model.eval()
    s=p.s=ck['state']
    assert (s['task'],s['phase'],s['merges'],s['history'].committed)==(1,'task_start',[0],{0})
    cm=torch.tensor(s['stages'][0]['branch_readouts']['full']['confusion'])
    counts=accuracy(cm,20)
    assert (counts['hits'],counts['samples'])==(514,543)
    s.update(weight_steps={},oat_means=s['stat_branches']['full']['means'],scores={1:counts},trajectory={})
    restore_rng(ck['rng'])
    if training:
        p.save()
    log('loaded',ARM,counts['hits'],counts['samples'],guard())
    return p


def path(t,r):
    return OUT/f'point{t:02}_{r}.pt'


def load(t,r):
    return torch.load(path(t,r),map_location='cpu',weights_only=True)


def key(t,r):
    return dict(seed=0,track=ARM,stage=t,round=r)


def finite(items):
    return all(math.isfinite(float(v)) for v in items)
