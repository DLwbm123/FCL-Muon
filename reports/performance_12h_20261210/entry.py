import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import torch
from fcl.checkpoint import restore_rng
from fcl.math import rrs
from research.adamw_combined.pilot import AdamAdapter
from research.adamw_t10.storage import write
from research.head_regmean.pilot import observe
from research.stat_ablation.oat_oracle import accuracy
from research.stat_ablation.runtime import build, setup
from reports.adamw_equal_spectrum_20261207.run import Pilot, selfcheck
from reports.client_ssb_t10_20261206.run import net_step


from design import configure
from reports.adamw_equal_spectrum_20261207.run import classify, choose_weights, fit, nested_basis, lda


class PairedPilot(Pilot):
    def adapter_optimizer(self, parameters, state):
        return super().adapter_optimizer(parameters, state) if self.equal else AdamAdapter(parameters)

    def score(self):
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
        means = torch.cat((s['oat_means']@transform.T+intercept,current['means'][-self.cfg["cpt"]:]))
        _,w,b = lda(means,current['scatter'],current['counts'].sum())
        z,y = self.evaluation_features()
        s['oat_means'] = means
        return classify(z,y,w,b,self.cfg["cpt"]*s["task"])


def main():
    setup()
    selfcheck()
    lane = Path.cwd()
    source = Path(os.environ['STUDY_ROOT'])
    checkpoint = source / 'src/runs/rrs_shared/T1.pt'
    clock = json.loads((lane.parent/'clock.json').read_text())
    pilot = build(clock, pilot_class=PairedPilot)
    pilot.equal = bool(int(os.environ['WRITE_VARIANT']))
    condition = os.environ['CONDITION']
    cpt = pilot.cfg['cpt']
    original_cfg = dict(pilot.cfg)
    roster = configure(pilot, condition)
    assert pilot.cfg['rank'] == 32 and pilot.cfg['seed'] == int(os.environ['RUN_SEED'])
    assert pilot.cfg['lr'] == .0002 and pilot.cfg['route']['mode'] == 'rrs'
    pilot.out = lane
    os.environ['STUDY_ROOT'] = str(lane)
    identity = dict(pilot.identity)
    pilot.identity['method'] = f'performance_{condition}_{int(pilot.equal)}'
    if (lane/'latest.pt').exists():
        pilot.restore()
    else:
        cp = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert cp['config'] == original_cfg and cp['identity'] == identity
        pilot.model.add_head(cpt)
        pilot.model.load_state_dict(cp['model'], strict=True)
        for name, adapter in pilot.model.adapters.items():
            adapter.merged = cp['merged_flags'][name]
            assert adapter.merged
        pilot.s = cp['state']
        assert (pilot.s['task'], pilot.s['phase'], pilot.s['merges']) == (1,'task_start',[0])
        restore_rng(cp['rng'])
        del cp
        cm = torch.tensor(pilot.s['stages'][0]['branch_readouts']['full']['confusion'])
        counts = dict(accuracy(cm,cpt), old_within_hits=0, old_to_new=0, new_to_old=0)
        pilot.s.update(weight_steps={}, oat_means=pilot.s['stat_branches']['full']['means'], scores={1:counts})
        pilot.save()
        print('Shared T1 restored', pilot.cfg['seed'], flush=True)

    def record(t):
        counts = pilot.s['scores'][t]
        steps = pilot.s['weight_steps'].get(t)
        visits = [r for r in pilot.s['training_records'] if r['task']==t-1]
        nsteps = sum(r['steps'] for r in visits)
        if t > 1:
            groups = pilot.manifest['partitions']['train'][t-1]
            assert nsteps == 25*sum(math.ceil(len(g)/16) for g in groups)
            assert sum(r['visited'] for r in visits) == 25*sum(map(len,groups))
            if pilot.equal:
                assert steps['n'] == nsteps and steps['matrices'] == nsteps*24
        if condition == 'cifar' and not pilot.equal:
            archived = json.loads((source/f'src/reports/rrs_shared/T{t}.json').read_text())
            assert pilot.s['stages'][t-1]['branch_readouts']['full']['confusion'] == archived['stages'][t-1]['branch_readouts']['full']['confusion'], f'Full replay mismatch T{t}'
        row = dict(seed=pilot.cfg['seed'], stage=t, basis='rrs', condition=condition, roster=roster.get(t), visits=sum(r['visited'] for r in visits),
                   arm='equal' if pilot.equal else 'adamw', counts=counts, steps=steps,
                   communication=pilot.s.get('communication'), local_steps=nsteps,
                   task_net=net_step(lane/f'factors_{t:02}.pt') if t>1 else None)
        write(lane, lane/f'stage{t:02}.json', row)

    for prior in sorted(pilot.s['history'].committed):
        if not (lane/f'stage{prior+1:02}.json').exists():
            record(prior+1)
    while pilot.s['phase'] != 'complete' and pilot.s['task'] < int(os.environ['CAP']):
        phase = pilot.s['phase']
        t = pilot.s['task']+1
        if phase == 'ready_evaluation':
            with observe(pilot.model):
                pilot.s['scores'][t] = pilot.score()
        pilot.step()
        if phase == 'committed':
            pilot.restore()
            assert pilot.s['history'].committed == set(range(t))
            record(t)
            print('Completed', t, pilot.s['scores'][t], flush=True)
    print('Complete', flush=True)


if __name__ == '__main__':
    main()
