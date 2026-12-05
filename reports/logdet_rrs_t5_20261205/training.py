"""Change the shared input basis at T2–T5 while using the frozen trainer."""

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from fcl.checkpoint import restore_rng
from fcl.math import rrs
from logdet_probe import select_from_scatter
from probe import LAYERS, candidate_pool, exposure, match_exposure, reference_frame
from research.adamw_t10.storage import write
from research.route_compare_20261102.pilot import split_support_query
from research.stat_ablation.pilot import AblationPilot
from research.stat_ablation.runtime import build
from research.stat_ablation.worker import main


def pooled_moments(projected, labels, classes):
    counts = projected[0].new_zeros(classes)
    sums = projected[0].new_zeros(classes, projected[0].shape[1])
    gram = sums.new_zeros(sums.shape[1], sums.shape[1])
    for x, y in zip(projected, labels, strict=True):
        if len(y):
            indicators = F.one_hot(y, classes).to(x.dtype)
            counts += indicators.sum(0)
            sums += indicators.T@x
            gram += x.T@x
    if bool((counts <= 0).any()):
        raise ValueError('The frozen support must contain every new class')
    n = counts.sum()
    global_sum = sums.sum(0)
    class_second = sums.T@(sums/counts[:, None])
    between = (class_second-torch.outer(global_sum, global_sum)/n)/n
    within = (gram-class_second)/n
    return (between+between.T)*.5, (within+within.T)*.5


def select(mode, original, current, historic, features, labels, classes):
    rank = len(original)
    offline_reference, _ = rrs(current, historic, rank)
    pool, _, _ = candidate_pool(current, historic, offline_reference, 2*rank)
    frame, reference, _ = reference_frame(pool, offline_reference)
    deployed = torch.linalg.qr(original.double().T).Q
    offline = frame @ reference
    if float((offline-deployed@(deployed.T@offline)).norm()) > 1e-5:
        raise ArithmeticError('Offline and training RRS reference projectors differ')
    s, h = frame.T @ current @ frame, frame.T @ historic @ frame
    between, within = pooled_moments([x@frame for x in features], labels, classes)
    h_ref, s_ref = exposure(deployed, historic), exposure(deployed, current)
    diagnostics = {}
    if mode == 'pooled':
        basis = reference
        strength = 0.
        for weight in (.25, .125, .0625, .03125):
            if float(between.trace()) <= 1e-12:
                break
            utility = s/s.trace()+weight*between/between.trace()
            trial = match_exposure(utility, h/h.trace(), reference)
            if exposure(trial, s) >= .99*exposure(reference, s):
                basis, strength = trial, weight
                break
        diagnostics['strength'] = strength
    else:
        basis, diagnostics = select_from_scatter(s, h, reference, within, between)

    candidate = (basis.T @ frame.T).float()
    exposed = exposure(candidate.double().T, historic)/h_ref
    covered = exposure(candidate.double().T, current)/s_ref
    changed = float((basis-reference@(reference.T@basis)).norm()/rank**.5)
    torch.testing.assert_close(candidate@candidate.T, torch.eye(rank, dtype=candidate.dtype), atol=1e-6, rtol=1e-6)
    if abs(exposed-1) > 1e-6 or covered < .99-1e-6:
        raise ArithmeticError('Deployed FP32 basis failed the frozen exposure or coverage bound')
    return candidate if changed > 1e-10 else original, dict(
        history_ratio=exposed, current_ratio=covered, projector_shift=changed, **diagnostics)


class ContrastPilot(AblationPilot):
    @torch.no_grad()
    def initialize_task(self):
        task = self.s['task']
        if task == 0:
            return super().initialize_task()
        classes = self.cfg['cpt']
        support, _ = split_support_query(self.manifest, task, self.cfg['clients'], classes,
                                         self.cfg['route']['split_seed'])
        descriptors = {layer:[] for layer in LAYERS}

        def capture(layer):
            def hook(adapter, arguments):
                if adapter.collect:
                    descriptors[layer].append(arguments[0][:, 1:].mean(1).cpu().double())
            return hook

        hooks = [self.model.adapters[layer].register_forward_pre_hook(capture(layer)) for layer in LAYERS]
        try:
            super().initialize_task()
        finally:
            for hook in hooks:
                hook.remove()

        targets = self.manifest['labels']['train']
        labels = [torch.tensor([targets[i]-task*classes for i in ids], dtype=torch.long) for ids in support]
        mode = self.cfg['spectral_variant']
        result = {}
        for layer in LAYERS:
            adapter = self.model.adapters[layer]
            original = adapter.A.cpu().clone()
            images = torch.cat(descriptors[layer]).split([len(y) for y in labels])
            candidate, receipt = select(mode, original, self.s['pending'][layer],
                                        self.s['history'].raw[layer], images, labels, classes)
            adapter.A.copy_(candidate)
            result[layer] = receipt
        self.s['route_records'][-1]['spectral_fit'] = result
        self.s['route_records'][-1]['changed_layers'] = sum(v['projector_shift']>1e-10 for v in result.values())
        self.event('class_basis', layers=result)
        print(json.dumps({'stage':task+1, 'basis':result}), flush=True)


def initialize(pilot, reports):
    archive = Path(os.environ['ANCHOR_ROOT'])
    snapshot = torch.load(archive/'src/runs/rrs_shared/T1.pt', map_location='cpu', mmap=True, weights_only=False)
    config = dict(pilot.cfg)
    mode = config.pop('spectral_variant')
    if snapshot['config'] != config or mode not in ('pooled', 'logdet'):
        raise ValueError('Anchor training configuration differs from the frozen experiment')
    for key in ('weights_sha256', 'manifest_sha256', 'seed'):
        if snapshot['identity'][key] != pilot.identity[key]:
            raise ValueError(f'Anchor identity mismatch: {key}')
    state = snapshot['state']
    if (state['task'] != 1 or state['phase'] != 'task_start' or state['merges'] != [0]
            or state['history'].committed != {0} or snapshot['head_count'] != 1
            or not all(snapshot['merged_flags'].values())):
        raise ValueError('Expected the complete T1 committed state')
    receipt = json.loads((archive/'src/reports/rrs_shared/T1.json').read_text())
    if json.loads(json.dumps(state['stages'])) != receipt['stages'] or receipt['status'] != 'evaluated_and_reload_verified':
        raise ArithmeticError('T1 checkpoint and published baseline record differ')
    pilot.model.add_head(pilot.cfg['cpt'])
    pilot.model.load_state_dict(snapshot['model'], strict=True)
    for layer, adapter in pilot.model.adapters.items():
        adapter.merged = snapshot['merged_flags'][layer]
    pilot.s = state
    restore_rng(snapshot['rng'])
    pilot.save()
    write(Path(os.environ['STUDY_ROOT']), reports/'T1.json', dict(receipt, reused_anchor=True))
    print(json.dumps({'ready':True, 'anchor_task':1, 'train_from':2}), flush=True)


if __name__ == '__main__':
    main(pilot_builder=lambda clock:build(clock, pilot_class=ContrastPilot), initialize=initialize)
