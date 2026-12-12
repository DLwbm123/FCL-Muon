"""Fixed one-arm training program. Inputs are the archived shared T1 and a seed."""
import csv
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from entry import PairedPilot
from fcl.checkpoint import restore_rng
from research.adamw_t10.storage import write
from research.head_regmean.pilot import observe
from research.stat_ablation.runtime import setup,build
from reports.adamw_equal_spectrum_20261207.run import selfcheck
from reports.client_ssb_t10_20261206.run import net_step

from basis import construct, logits, sufficient, whitening
from forward import exclusive, initial_rows, origin
from heads import classifiers, export, score
from safety import ROOT,guard


class FramePilot(PairedPilot):
    def budget(self):
        super().budget()
        if time.time() >= self.clock['deadline']-180:
            raise TimeoutError('training reserve')

    def initialize_task(self):
        super().initialize_task()
        s = self.s
        assert self.cfg['task_end_statistics'] and s['task']>=1 and not s['anchor_features']
        assert all(not a.merged and not a.Bq.count_nonzero() and not a.Bv.count_nonzero()
                   for a in self.model.adapters.values())
        old = s['branch_anchors']['full']
        old_means = s['oat_means']
        # Move the already required pre-update pass to the start. As in the
        # original simulator, all paired features stay local to the client path.
        with observe(self.model):
            for k in range(self.cfg['clients']):
                assert self.ids('train',s['task'],k)
                s['anchor_features'][k] = self._features(k)
            packets = sufficient(s['anchor_features'].values(),self.cfg['cpt'])
            transformation,extra,err = construct(old_means,packets,whitening(old),self.cfg['clients'])
            current = self.model.rows[-1]
            norm = current.norm(dim=1,keepdim=True)
            current.copy_(transformation.pop('initial').to(current)*norm)
            if (current.norm(dim=1,keepdim=True)-norm).abs().max()>1e-5:
                raise ArithmeticError('initial head scale mismatch')
            s['coordinates'] = transformation
            self.device_coordinates = None
            for k,n in extra.items():
                self.charge(k,n)
            s['extra'][s['task']+1] = dict(**extra,unit_error=err,
                nonempty=sum(int((c>0).sum()) for c,_ in packets))
            print('coordinate check',s['task']+1,err,sum(extra.values()),flush=True)

    def backward_loss(self,x,y):
        if getattr(self,'device_coordinates',None) is None:
            self.device_coordinates = {k:v.to(self.device) for k,v in self.s['coordinates'].items()}
        z = F.normalize(self.model.backbone.forward_features(x)[:,0],dim=1)
        s = logits(z,self.model.rows[-1],self.device_coordinates)
        loss = F.cross_entropy(self.cfg['cosine_scale']*s,y)
        if not torch.isfinite(loss):
            raise ArithmeticError('non-finite client loss')
        loss.backward()
        return loss

    def paired(self):
        self.keep_test = True
        try:
            ref = super().score()
            z,y = self.test_cache
        finally:
            self.keep_test = False
            self.test_cache = None
        current = self.s['stat_branches']['full']
        means = self.s['oat_means']
        t = self.s['task']+1
        rows = score(z,y,means,current,'ir',self.cfg['seed'],'shared',t,'cuda',verify=False)
        assert all(rows[0][k]==v for k,v in ref.items())
        # Keep the linear angular classifier on the deployable buffers. Old
        # class statistics and the separate reference branch stay untouched.
        w,b = classifiers(means,current)[0]['angle']
        self.model.deploy(w,b)
        m = self.model
        assert int(m.lda_classes)==len(w)
        pred = F.linear(z.to(self.device),m.lda_weight[:len(w)],m.lda_bias[:len(w)]).argmax(1).cpu()
        assert int((pred==y).sum())==rows[1]['hits']
        self.s['paired'][t]=rows


def start(seed,lane):
    source = origin('ir',seed)
    os.environ.update(STUDY_ROOT=str(source),TORCH_HOME=str(source/'cache'))
    clock = json.loads((ROOT/'clock.json').read_text())
    p = build(clock,pilot_class=FramePilot)
    assert p.cfg['rank']==32 and p.cfg['seed']==seed and p.cfg['cpt']==20 and p.cfg['alpha']==.05
    assert p.cfg['route']['mode']=='rrs' and p.cfg['head_rank']==64 and p.cfg['lr']==.0002
    assert (p.cfg['batch'],p.cfg['cosine_scale'],p.cfg['clients'],p.cfg['epochs'],p.cfg['rounds'])==(16,16,10,5,5)
    assert not p.cfg.get('retain_task_checkpoints',True)
    p.equal=True
    p.out=lane
    os.environ['STUDY_ROOT']=str(lane)
    identity=dict(p.identity)
    p.identity['method']='client_common_metric_1'
    if (lane/'latest.pt').exists():
        p.restore()
        return p
    cp = torch.load(source/'src/runs/rrs_shared/T1.pt',map_location='cpu',weights_only=False)
    assert cp['identity']==identity and cp['config']==p.cfg
    p.model.add_head(20)
    p.model.load_state_dict(cp['model'],strict=True)
    for k,a in p.model.adapters.items():
        a.merged=cp['merged_flags'][k]
        assert a.merged
    p.s = cp['state']
    assert (p.s['phase'],p.s['task'],p.s['merges'])==('task_start',1,[0])
    initial=p.s['stat_branches']['full']
    rows=initial_rows(cp,initial,'ir',seed,'equal',20)
    for r in rows:
        r['arm']='shared'
    p.s.update(weight_steps={},oat_means=initial['means'],paired={1:rows},extra={})
    restore_rng(cp['rng'])
    del cp
    p.save()
    return p


def record(p,t,steps):
    if t==1:
        return
    seed=p.cfg['seed']
    visits=[r for r in p.s['training_records'] if r['task']==t-1]
    groups=p.manifest['partitions']['train'][t-1]
    actual=sum(v['steps'] for v in visits)
    n=sum(v['visited'] for v in visits)
    weights=p.s['weight_steps'][t]
    assert len(visits)==50 and n==25*sum(map(len,groups))
    assert actual==25*sum(math.ceil(len(g)/16) for g in groups)==steps[seed,t]
    assert weights['n']==actual and weights['matrices']==actual*24
    assert len(p.s['paired'][t])==2 and len(p.s['merges'])==t
    obj=dict(seed=seed,stage=t,visits=n,optimizer_steps=actual,steps=weights,
             communication=p.s['communication'],extra=p.s['extra'][t],
             task_net=net_step(p.out/f'factors_{t:02}.pt'),counts=p.s['paired'][t])
    write(p.out,p.out/f'stage{t:02}.json',obj)
    export(p.out/'prefix.csv',[r for j in range(1,t+1) for r in p.s['paired'][j]])
    print('verified',seed,t,actual,guard(),time.time(),flush=True)


def main():
    locks=exclusive()
    setup()
    selfcheck()
    seed=int(os.environ['RUN_SEED'])
    assert seed in (0,1,2)
    lane=ROOT/str(10+seed)
    lane.mkdir(exist_ok=True)
    if not (lane/'latest.pt').exists():
        deadline=json.loads((ROOT/'clock.json').read_text())['deadline']
        assert deadline-time.time()>=2700
    guard()
    with (ROOT/'control.csv').open() as f:
        steps={(int(r['seed']),int(r['stage'])):int(r['local_steps']) for r in csv.DictReader(f)
               if r['basis']=='rrs' and r['arm']=='equal' and int(r['stage'])>1}
    assert len(steps)==27
    p = start(seed,lane)
    print('loaded',seed,p.s['task'],p.s['phase'],time.time(),flush=True)
    if p.s['phase'] in ('task_start','complete') and p.s['task']>1:
        if not (lane/f"stage{p.s['task']:02}.json").exists():
            record(p,p.s['task'],steps)
    while p.s['phase']!='complete':
        phase=p.s['phase']
        t=p.s['task']+1
        if phase in ('task_start','ready_evaluation','committed'):
            guard()
        if phase=='ready_evaluation':
            with observe(p.model):
                p.paired()
        p.step()
        if phase=='committed':
            p.restore()
            assert p.s['history'].committed==set(range(t))
            record(p,t,steps)
    assert set(p.s['paired'])==set(range(1,11))
    print('complete',seed,time.time(),guard())


if __name__=='__main__':
    main()
