"""Six independent starts. Each fork can enter only round zero. No test evaluation."""
import copy
import csv
import json
import os
import random
import time

import numpy as np
import torch

from fcl.checkpoint import rng_state, restore_rng
from research.aggregation_utility.pilot import split_indices
from research.route_compare_20261102.pilot import split_support_query
from research.rrs_compression.codec import encode, decode
from research.stat_ablation.runtime import setup, build
from research.stat_ablation.oat_oracle import train_features
from research.stat_ablation.oat_replay import packed
from reports.adamw_equal_spectrum_20261207.run import Pilot, selfcheck

# Sibling scripts in reports/spectral_readout_20261212 on PYTHONPATH.
from forward import origin, factor_path, exclusive
from heads import export
from measure import advance
from safety import guard, ROOT
from predict import ARMS, readout, select, evaluate

TARGETS = (2, 5, 10)


def log(*args):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), *args, flush=True)


class Runner(Pilot):
    def save(self):
        pass

    def event(self, kind, **values):
        if kind == 'RRS':
            self.ridge[values['layer']] = values['jitter']

    def evaluate(self, *args, **kwargs):
        raise RuntimeError('No official test forward allowed')

    def aggregate_rrs_client(self, totals, statistics, client):
        # Same compressed additions in the same order. Temporarily retain decoded matrices.
        for name, statistic in statistics.items():
            self.budget()
            packet = encode(statistic, rank=64, mode='lowrank_diag')
            decoded, _ = decode(packet)
            totals[name] += decoded
            if self.collect_packets:
                group = self.packets.setdefault(name, [])
                assert len(group) == client
                group.append(decoded.numpy())

    def step(self):
        assert self.s['task']+1 in TARGETS and self.s['round'] == 0
        assert self.s['phase'] in ('round_start', 'clients', 'local_done')
        assert self._rrs_support is not None
        return super().step()


def reset(seed, t):
    n = 202612130 + 100*seed + t
    np.random.seed(n)
    random.seed(n)
    torch.manual_seed(n)


def groups(p, seed, t):
    support, val = split_support_query(p.manifest, t-1, 10, 20, 76103)
    labels = p.manifest['labels']['train']
    fit, query = zip(*(split_indices(ids, labels, t-1, k, 20, 20261213+100000*seed, .25)
                       for k, ids in enumerate(support)))
    all_ids = [v for g in (fit, query, val) for ids in g for v in ids]
    assert len(set(all_ids)) == len(all_ids) and sorted(all_ids) == sorted(p.ids('train', t-1))
    for g in (fit, query, val):
        assert min(map(len, g)) and len({labels[v] for ids in g for v in ids}) == 20
    assert sum(map(len, support)) == p.s['stats_records'][-1]['samples']
    weights = np.array(list(map(len, support)), dtype=float)
    return support, fit, query, val, weights/weights.sum()


@torch.no_grad()
def apply(p, matrices, virtual):
    for k, a in p.model.adapters.items():
        basis, bq, bv = matrices[k]
        assert not a.merged
        a.A.copy_(basis)
        if virtual:
            a.Bq.copy_(bq)
            a.Bv.copy_(bv)
        else:
            a.Bq.zero_()
            a.Bv.zero_()


def train(p, support, original_head, start_rng):
    t = p.s['task'] + 1
    assert p.s['phase'] == 'round_start' and not p.model.training
    assert all(v.count_nonzero() == 0 for v in p.model.b_parameters())
    with torch.no_grad():
        p.model.rows[-1].copy_(original_head)
    p.model.zero_grad(set_to_none=True)
    p.s.update(round=0, weight_steps={}, training_records=[], next_client=0,
               client_states={k: dict(m=[]) for k in range(10)})
    p._rrs_support = support
    restore_rng(start_rng)
    try:
        p.step()
        for k in range(10):
            assert p.s['phase'] == 'clients' and p.s['next_client'] == k
            p.step()
        assert p.s['phase'] == 'local_done' and p.s['sizes'] == list(map(len, support))
        p.step()
    finally:
        p._rrs_support = None
    assert p.s['phase'] == 'round_start' and p.s['round'] == 1
    records = p.s['training_records']
    stats = p.s['weight_steps'][t]
    assert len(records) == 10 and stats['n'] == sum(r['steps'] for r in records)
    for k, (r, group) in enumerate(zip(records, support)):
        assert r['client'] == k and r['visited'] == len(group)*5 and r['round'] == 0
        assert r['steps'] == ((len(group)+15)//16)*5
    assert stats['matrices'] == 24*stats['n']
    return records, stats, rng_state()


def trial(p, seed, t, prev, means, ref):
    guard()
    prefix = f'{seed}_{t:02d}'
    key = dict(seed=seed, stage=t)
    support, fit, query, val, weights = groups(p, seed, t)
    original_head = p.model.rows[-1].detach().clone()
    reset(seed, t)
    start_rng = rng_state()
    head = readout(p, fit, prev, means)
    picks = select(p, fit, query, weights, head, log)
    # No V feature extraction before all three choices have been fixed.
    export(ROOT/f'layers_{prefix}.csv', [dict(**key, arm=arm, **r)
                                         for arm in ARMS for r in picks[arm][1]])
    before = evaluate(p, val, head)
    rng_end, repeats = None, {}
    for arm in ARMS:
        guard()
        matrices, details, cert, predicted = picks[arm]
        out = ROOT/f'clients_{prefix}_{arm}.csv'
        if out.exists():
            with out.open() as f:
                done = list(csv.DictReader(f))
            assert len(done) == 10
            assert all(abs(float(row['U']) - pr['U']) < 1e-10 and
                       abs(float(row['before_loss']) - bef['loss']) < 1e-10
                       for row, pr, bef in zip(done, predicted, before))
            log('recovered', prefix, arm)
            continue
        log('fork', prefix, arm)
        apply(p, matrices, True)
        virtual = evaluate(p, val, head)
        apply(p, matrices, False)
        records, stats, end = train(p, support, original_head, start_rng)
        if rng_end is None:
            rng_end = end
        else:
            assert torch.equal(end['torch'], rng_end['torch'])
            assert torch.equal(end['cuda'][0], rng_end['cuda'][0])
        after = evaluate(p, val, head)
        fingerprint = tuple(d['pick'] for d in details)
        if fingerprint in repeats:
            assert repeats[fingerprint] == (virtual, after)
        repeats[fingerprint] = (virtual, after)
        rows = []
        for k, (b, j, r, pred, rec) in enumerate(zip(before, virtual, after, predicted, records)):
            row = dict(**key, arm=arm, slot=k, fit=len(fit[k]), query=len(query[k]), val=len(val[k]),
                       weight=weights[k], **pred, J=b['loss']-j['loss'], R=b['loss']-r['loss'],
                       visits=rec['visited'], steps=rec['steps'])
            for name, obs in zip(('before', 'virtual', 'round'), (b, j, r)):
                row.update({f'{name}_{metric}': value for metric, value in obs.items()})
            rows.append(row)
        assert p.accesses['test_loaded'] == 0
        export(ROOT/f'check_{prefix}_{arm}.csv', [dict(**key, arm=arm, **ref, **cert, **stats,
            visits=sum(r['visits'] for r in rows), test_images=p.accesses['test_loaded'])])
        export(out, rows)
        log('round complete', prefix, arm, 'steps', stats['n'], 'weighted', float(weights @ [r['R'] for r in rows]),
            'minimum', min(r['R'] for r in rows), 'bytes', guard())


def load(seed):
    source = origin('ir', seed)
    os.environ.update(STUDY_ROOT=str(source), TORCH_HOME=str(source/'cache'))
    clock = json.loads((ROOT/'clock.json').read_text())
    clock['deadline'] -= 180
    p = build(clock, pilot_class=Runner)
    p.out = ROOT
    os.environ['STUDY_ROOT'] = str(ROOT)
    cfg = p.cfg
    assert cfg['seed'] == seed and cfg['rank'] == 32 and cfg['alpha'] == .05
    assert cfg['route']['mode'] == 'rrs' and cfg['clients'] == 10 and cfg['head_rank'] == 64
    assert cfg['route']['optimizer'] == 'adamw' and cfg['route']['split_seed'] == 76103
    assert cfg['task_end_statistics'] and cfg['cpt'] == 20 and cfg['cosine_scale'] == 16
    assert cfg['lr'] == .0002 and cfg['batch'] == 16 and cfg['rounds'] == cfg['epochs'] == 5
    assert cfg['rrs_compression']['mode'] == 'lowrank_diag' and cfg['rrs_compression']['rank'] == 64
    assert not any(k in cfg for k in ('server_round2', 'server_ssb'))
    cp = torch.load(source/'src/runs/rrs_shared/T1.pt', map_location='cpu', weights_only=False)
    assert cp['identity'] == p.identity and cp['config'] == cfg
    assert cp['state']['merges'] == [0] and cp['state']['task'] == 1
    cfg['diagnostic_tasks'] = []
    p.model.add_head(20)
    p.model.load_state_dict(cp['model'], strict=True)
    for k, a in p.model.adapters.items():
        a.merged = cp['merged_flags'][k]
        assert a.merged
    p.model.eval()
    p.s['history'] = cp['state']['history']
    assert p.s['history'].committed == {0}
    prev = cp['state']['stat_branches']['full']
    return p, prev, prev['means']


def check_ref(p, payload):
    maximum = projector = 0.
    for k, a in p.model.adapters.items():
        expected = payload['layers'][k][0].double()
        ref = a.A.detach().cpu().double()
        maximum = max(maximum, float((ref-expected).abs().max()))
        projector = max(projector, float((ref.T @ ref - expected.T @ expected).norm()))
    assert maximum <= 1e-5 and projector <= 1e-5, (maximum, projector)
    return dict(max_abs_reference=maximum, max_projector=projector)


@torch.no_grad()
def advance_archive(p, t, payload, state, centers):
    # Original archive only, never the fork's model, data restriction or updates.
    assert p._rrs_support is None
    assert all(v.count_nonzero() == 0 for v in p.model.b_parameters())
    pre = train_features(p, t)
    for k, a in p.model.adapters.items():
        for dst, src in zip((a.A, a.Bq, a.Bv), payload['layers'][k], strict=True):
            assert src.dtype == dst.dtype == torch.float32 and src.shape == dst.shape
            dst.copy_(src)
    post = train_features(p, t)
    packets = packed(p, pre, post, t)
    state, centers = advance(packets, pre, post, state, centers, 20)
    assert int(state['counts'].sum()) == sum(len(p.ids('train', j)) for j in range(t))
    for a in p.model.adapters.values():
        a.merge()
    p.s['history'].commit(t-1, p.s.pop('pending'))
    return state, centers


def verify_end(p, state, centers, seed):
    final = torch.load(factor_path(2+seed, 10).with_name('latest.pt'), map_location='cpu',
                       mmap=True, weights_only=False)
    assert final['state']['phase'] == 'complete' and final['config']['seed'] == seed
    old = final['state']['stat_branches']['full']
    def error(a, b):
        return float((a.detach().cpu().double()-b.double()).abs().max())
    def relative(a, b):
        return float((a.double()-b.double()).norm()/b.double().norm())
    base = max(error(a.base.weight, final['model'][f'backbone.blocks.{k}.attn.qkv.base.weight'])
               for k, a in p.model.adapters.items())
    hist = max(relative(h, final['state']['history'].raw[k]) for k, h in p.s['history'].raw.items())
    mu = error(centers, final['state']['oat_means'])
    scatter = relative(state['scatter'], old['scatter'])
    assert max(base, hist, mu, scatter) <= 1e-5, (base, hist, mu, scatter)
    assert p.accesses['test_loaded'] == 0
    return dict(seed=seed, qkv_max_abs=base, history_rel=hist, center_max_abs=mu,
                scatter_rel=scatter, **p.accesses)


def run(seed):
    done = ROOT/f'end_{seed}.csv'
    if done.exists():
        return
    log('initializing', seed, guard())
    p, prev, means = load(seed)
    for t in range(2, 11):
        guard()
        active = t in TARGETS and any(not (ROOT/f'clients_{seed}_{t:02d}_{arm}.csv').exists() for arm in ARMS)
        p.collect_packets = active
        p.packets, p.ridge = {}, {}
        p.s.update(task=t-1, round=0, phase='task_start', stat_branches={'full': prev}, unified_stats=prev)
        reset(seed, t)
        p.initialize_task()
        path = factor_path(2+seed, t)
        receipt = json.loads(path.with_name(f'stage{t:02d}.json').read_text())
        assert receipt['seed'] == seed and receipt['task'] == t and 'equal' in receipt
        payload = torch.load(path, map_location='cpu', weights_only=True)
        assert payload['task'] == t and len(payload['layers']) == len(p.model.adapters) == 12
        ref = check_ref(p, payload)
        log('basis', seed, t, ref)
        if active:
            anchor = p.model
            p.model = copy.deepcopy(anchor)
            try:
                trial(p, seed, t, prev, means, ref)
            finally:
                p.model = anchor
        prev, means = advance_archive(p, t, payload, prev, means)
        log('restored', seed, t)
    check = verify_end(p, prev, means, seed)
    export(done, [check])
    log('closed', check, guard())


if __name__ == '__main__':
    locks = exclusive()
    setup()
    selfcheck()
    for seed in (0, 1):
        run(seed)
        torch.cuda.empty_cache()
    log('complete', guard())
