import csv
import json
import math
import os
from pathlib import Path

import torch

from fcl.checkpoint import restore_rng
from research.adamw_combined.pilot import AdamAdapter
from research.adamw_t10.storage import write
from research.head_regmean.pilot import observe
from research.stat_ablation.oat_oracle import accuracy
from research.stat_ablation.runtime import build, setup
from reports.adamw_equal_spectrum_20261207.run import Pilot, selfcheck


class ScaledAdam(AdamAdapter):
    def step(self, lr):
        super().step(lr * self.multiplier)


def decompose(deltas, weights, metric):
    # Flatten only after applying the per-layer input metric.
    weighted = deltas * weights[:, None, None]
    products = (weighted @ metric).flatten(1) @ weighted.flatten(1).T
    own = products.diag().sum()
    cross = 2 * products.triu(1).sum()
    total = weighted.sum(0)
    net = ((total @ metric) * total).sum()
    assert torch.isfinite(products).all() and abs(net-own-cross) <= 1e-9*(1+own.abs()+net.abs())
    return dict(own=own.item(), cross=cross.item(), net=net.item())


class ObservedPilot(Pilot):
    def adapter_optimizer(self, parameters, state):
        if self.arm == 'equal':
            return super().adapter_optimizer(parameters, state)
        opt = ScaledAdam(parameters)
        opt.multiplier = self.multiplier
        return opt

    def local_gram(self, client):
        result = super().local_gram(client)
        self.s.setdefault('endpoints', {})[client] = [
            b.detach().cpu().clone() for b in self.model.b_parameters()]
        return result

    @torch.no_grad()
    def record_round(self):
        s = self.s
        points = s['endpoints']
        clients = sorted(points)
        task, rnd = s['task'], s['round']
        sizes = [len(self.ids('train',task,k)) for k in clients]
        assert sizes == s['sizes'] and sum(sizes)==len(self.ids('train',task))
        weights = torch.tensor(sizes,device=self.device,dtype=torch.float64)/sum(sizes)
        rows = []
        for layer,(name,adapter) in enumerate(self.model.adapters.items()):
            a = adapter.A.detach().double()
            history = s['history'].raw[name].to(a)
            for offset, base in enumerate((adapter.Bq,adapter.Bv)):
                idx = 2*layer+offset
                delta = torch.stack([points[k][idx] for k in clients]).to(a)-base.detach().double()
                approx = base.double()+(delta*weights[:,None,None]).sum(0)
                assert torch.allclose(approx,s['agg_B'][idx].to(a),atol=2e-7,rtol=2e-6)
                rows.append(dict(layer=str(name),projection=('Q','V')[offset],
                                 history=decompose(delta,weights,a@history@a.T),
                                 weight=decompose(delta,weights,a@a.T)))
        write(self.out,self.out/f'round{task+1:02}_{rnd+1}.json',rows)

    def fuse(self):
        self.record_round()
        self.s.pop('endpoints')
        super().fuse()


def main():
    setup()
    selfcheck()
    lane = Path.cwd()
    source = Path(os.environ['STUDY_ROOT'])
    clock = json.loads((lane.parent/'clock.json').read_text())
    p = build(clock,pilot_class=ObservedPilot)
    p.arm, p.multiplier = [('half',.5),('three_quarters',.75),('adamw',1.),('equal',1.)][int(lane.name)]
    assert p.cfg['seed']==2 and p.cfg['rank']==32 and p.cfg['lr']==.0002 and p.cfg['route']['mode']=='rrs'
    identity = dict(p.identity)
    p.out = lane
    os.environ['STUDY_ROOT'] = str(lane)
    p.identity['method'] = 'plasticity_'+p.arm
    with (lane.parent/'reference.csv').open() as f:
        ref={int(r['stage']):r for r in csv.DictReader(f) if r['basis']=='rrs' and r['seed']=='2' and r['arm']==('equal' if p.arm=='equal' else 'adamw')}
    if (lane/'latest.pt').exists():
        p.restore()
    else:
        cp=torch.load(source/'src/runs/rrs_shared/T1.pt',weights_only=False,map_location='cpu')
        assert cp['config']==p.cfg and cp['identity']==identity
        p.model.add_head(20)
        p.model.load_state_dict(cp['model'],strict=True)
        for name,adapter in p.model.adapters.items():
            adapter.merged=cp['merged_flags'][name]
            assert adapter.merged
        p.s=cp['state']
        assert (p.s['task'],p.s['phase'],p.s['merges'])==(1,'task_start',[0])
        restore_rng(cp['rng'])
        del cp
        counts=accuracy(torch.tensor(p.s['stages'][0]['branch_readouts']['full']['confusion']),20)
        counts.update(old_within_hits=0,old_to_new=0,new_to_old=0)
        p.s.update(weight_steps={},oat_means=p.s['stat_branches']['full']['means'],scores={1:counts})
        p.save()
        print('Shared T1 restored',p.arm,flush=True)

    def record(t):
        counts=p.s['scores'][t]
        if t==1 or p.multiplier==1.:
            assert all(int(ref[t][k])==v for k,v in counts.items()),f'Archived OAT64 mismatch at T{t}'
        if t>1:
            visits=[r for r in p.s['training_records'] if r['task']==t-1]
            groups=p.manifest['partitions']['train'][t-1]
            assert sum(r['visited'] for r in visits)==25*sum(map(len,groups))
            assert sum(r['steps'] for r in visits)==25*sum(math.ceil(len(g)/16) for g in groups)
            assert len(list(lane.glob(f'round{t:02}_*.json')))==p.cfg['rounds']
        write(lane,lane/f'stage{t:02}.json',dict(stage=t,arm=p.arm,**counts))

    for prior in sorted(p.s['history'].committed):
        if not (lane/f'stage{prior+1:02}.json').exists():
            record(prior+1)
    while p.s['phase']!='complete':
        phase=p.s['phase']
        t=p.s['task']+1
        if phase=='ready_evaluation':
            with observe(p.model):
                p.s['scores'][t]=p.score()
        p.step()
        if phase=='committed':
            p.restore()
            assert p.s['history'].committed==set(range(t))
            record(t)
            print('Completed',t,flush=True)
    print('Complete',flush=True)


if __name__=='__main__':
    main()
