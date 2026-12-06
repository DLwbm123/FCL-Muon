"""Continue the original paired T1 states with client-local SSB."""
import csv
import json
import math
import os
from pathlib import Path

import torch

from fcl.checkpoint import restore_rng
from fcl.math import ClientMuon
from research.adamw_t10.storage import write
from research.head_regmean.pilot import observe
from research.stat_ablation.oat import lda
from research.stat_ablation.oat_oracle import accuracy, test_matrix
from research.stat_ablation.pilot import AblationPilot
from research.stat_ablation.runtime import build, setup
from reports.transport_width_20261206.replay import choose_weights, fit, nested_basis


class MeasuredStep(ClientMuon):
    def __init__(self, parameters, state, pilot):
        super().__init__(parameters,state,[],[],False)
        self.pilot = pilot
        gram = torch.stack([a.A @ a.A.T for a in pilot.model.adapters.values()]).repeat_interleave(2,0)
        assert (gram-torch.eye(gram.shape[-1],device=gram.device)).abs().max() < 2e-5
        self.gram = gram

    @torch.no_grad()
    def step(self, lr):
        before = torch.stack(self.parameters)
        super().step(lr)
        delta = torch.stack(self.parameters)-before
        # tr(delta A A^T delta^T) uses the actual FP32 factor difference.
        squared = ((delta @ self.gram)*delta).sum(dtype=torch.float64).item()
        assert math.isfinite(squared) and squared >= 0
        value = math.sqrt(squared)
        rec = self.pilot.s['weight_steps'].setdefault(self.pilot.s['task']+1,
                        dict(n=0,total=0.,squares=0.,maximum=0.))
        rec['n'] += 1
        rec['total'] += value
        rec['squares'] += squared
        rec['maximum'] = max(rec['maximum'],value)


class Pilot(AblationPilot):
    def adapter_optimizer(self, parameters, state):
        return MeasuredStep(parameters,state,self)

    def oat_score(self):
        s = self.s
        current = s['stat_branches']['full']
        pairs = []
        for k in range(self.cfg['clients']):
            if not self.ids('train',s['task'],k):
                continue
            previous,y = s['anchor_features'][k]
            z,actual = self._features(k)
            assert torch.equal(y,actual)
            pairs.append((previous.double(),z.double()-previous.double()))
        weights,band,_ = choose_weights(pairs,s['branch_anchors']['full'])
        transform,intercept = fit(pairs,nested_basis(),None if math.isinf(band) else weights)[0][64]
        means = torch.cat((s['oat_means']@transform.T+intercept,current['means'][-20:]))
        _,w,b = lda(means,current['scatter'],current['counts'].sum())
        z,y = self.evaluation_features()
        s['oat_means'] = means
        return accuracy(test_matrix(z,y,w,b),20)


def net_step(path):
    layers = torch.load(path,map_location='cpu',weights_only=True)['layers']
    return math.sqrt(sum(float((b.double()@a.double()).square().sum())
                         for a,q,v in layers.values() for b in (q,v)))


def main():
    setup()
    lane = Path.cwd()
    archived = Path(os.environ['STUDY_ROOT'])/'src/runs/rrs_shared'
    clock = json.loads((lane.parent/'clock.json').read_text())
    p = build(clock,pilot_class=Pilot)
    baseline = {}
    with (lane.parent/'reference.csv').open() as f:
        for row in csv.DictReader(f):
            if int(row['seed'])==p.cfg['seed'] and row['arm']=='oat64':
                baseline[int(row['task'])]=row
    assert len(baseline)==10 and p.cfg['lr']==.0002 and p.cfg['route']['mode']=='rrs'
    p.out = lane
    os.environ['STUDY_ROOT'] = str(lane)
    p.identity = dict(p.identity,method='client_ssb_from_archived_t1')
    p.cfg['route']['optimizer']='muon'
    if (lane/'latest.pt').exists():
        p.restore()
    else:
        checkpoint = torch.load(archived/'T1.pt',map_location='cpu',weights_only=False)
        assert checkpoint['config']['seed']==p.cfg['seed'] and checkpoint['state']['merges']==[0]
        assert all(checkpoint['identity'][k]==v for k,v in p.identity.items() if k!='method')
        assert checkpoint['config']['route']['optimizer']=='adamw'
        p.model.add_head(p.cfg['cpt'])
        p.model.load_state_dict(checkpoint['model'],strict=True)
        for i,a in p.model.adapters.items():
            a.merged = checkpoint['merged_flags'][i]
            assert a.merged
        p.s = checkpoint['state']
        assert (p.s['phase'],p.s['task'],p.s['round'])==('task_start',1,0)
        restore_rng(checkpoint['rng'])
        del checkpoint
        p.s['weight_steps']={}
        p.s['oat_means']=p.s['stat_branches']['full']['means']
        cm=torch.tensor(p.s['stages'][0]['branch_readouts']['full']['confusion'])
        counts=accuracy(cm,20)
        assert all(v==int(baseline[1][k]) for k,v in counts.items())
        p.s['oat_rows']={1:counts}
        p.save()
        print('T1 restored',p.cfg['seed'],counts,flush=True)
    while p.s['phase']!='complete':
        old = p.s['phase']
        t = p.s['task']+1
        if old=='ready_evaluation':
            with observe(p.model):
                p.s['oat_rows'][t]=p.oat_score()
        p.step()
        if old=='committed':
            p.restore()
            counts=p.s['oat_rows'][t]
            assert all(counts[k]==int(baseline[t][k]) for k in ('samples','new_n','old_n'))
            stage_records=[r for r in p.s['training_records'] if r['task']==t-1]
            totals=p.s['weight_steps'][t]
            groups=[g for g in p.manifest['partitions']['train'][t-1] if g]
            assert sum(r['visited'] for r in stage_records)==25*sum(map(len,groups))
            assert totals['n']==sum(r['steps'] for r in stage_records)==25*sum(math.ceil(len(g)/16) for g in groups)
            assert p.s['history'].committed==set(range(t))
            receipt=dict(seed=p.cfg['seed'],task=t,counts=counts,local=totals,
                         adamw_net=net_step(archived/f'factors_{t:02}.pt'),
                         ssb_net=net_step(lane/f'factors_{t:02}.pt'),
                         t1_net=net_step(archived/'factors_01.pt') if t==2 else None)
            write(lane,lane/f'stage{t:02}.json',receipt)
            print('Completed',t,counts,flush=True)
    print('Complete',flush=True)


if __name__=='__main__':
    main()
