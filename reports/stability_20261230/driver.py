"""Single-seed prospective intervention with paired replay and a fixed T1 control."""
import gc
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import linear

import contrast
from objective import TeacherMixin
import sequence as sq
from sequence import guard, ROOT, save, log, worker, observe, features, packed, stage, base, setup
from research.stat_ablation.statistics import merge

ARCHIVE = Path(os.environ['SEQUENCE_ROOT'])
ORDER = ('FF', 'KD', 'Freeze', 'FF_cell', 'KD_cell')


def read(path):
    return json.loads(path.read_text())


class Runner(TeacherMixin, sq.Runner):
    pass


def prior(seed, t, P, inputs):
    stem = ARCHIVE / f'cache_{seed}_{t}'
    old = read(stem.with_suffix('.json'))
    assert old['sizes'] == list(map(len, P)) and old['visits'] == 25 * sum(map(len, P))
    assert old['perm'] == base.permutations(seed, t) and len(old['rounds']) == 5
    assert max(old['errors'].values()) <= 1e-5
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as arrays:
        assert np.array_equal(arrays['A'], inputs[2])
        return arrays['f'].astype(np.float32)


def train(p, seed, t, P, inputs):
    if t == 1:
        return prior(seed, t, P, inputs), None
    logname = f'fit_{seed}_{t}.json'
    path = ROOT / logname
    if path.is_file():
        info = read(path)
        tag = info['tag']
        assert all((ROOT / (tag + suf)).is_file() for suf in ['.npz', '.json'])
    else:
        tag = f'cache_{seed}_{t}'
        # Only a completed tuple (factors, fit diagnostics, round audit) can be reused.
        while any((ROOT / (tag + suf)).exists() for suf in ['.npz', '.json', '.part']):
            tag += '_new'
        p.begin()
    arrays, audit = base.train(p, P, seed, t, inputs, tag, base.permutations(seed, t))
    assert audit['visits'] == 25 * sum(map(len, P))
    assert len(audit['rounds']) == 5 and max(audit['errors'].values()) <= 1e-5
    if not path.exists():
        info = p.finish(P)
        info.update(tag=tag, round_error=max(audit['errors'].values()))
        save(logname, info)
    assert info['frozen'] and info['teacher_visits'] == audit['visits']
    return arrays['f'].astype(np.float32), info


def array(t):
    return t.detach().cpu().numpy().astype(np.float64)


def estimate(p, seed, t, P, previous, branch):
    inputs, pre = sq.initialize(p, seed, t, P)
    if branch == 'KD':
        assert torch.is_grad_enabled()
        B, info = train(p, seed, t, P, inputs)
    else:
        B, info = prior(seed, t, P, inputs), None
    state, mu, old = previous
    h, nxt, updated, _, mapping, post = sq.head(p, t, P, pre, state, mu, B)
    assert all(torch.equal(l, r) for (_, l), (_, r) in zip(pre, post, strict=True))
    distance = sum(float((x.double()-y.double()).square().sum())
                   for (x,_),(y,_) in zip(pre,post,strict=True)) / sum(map(len,P))
    model = None
    if t > 1:
        old_head = tuple(array(x) for x in old)
        variants, diag = contrast.fit(pre, post, old_head, array(mu), array(updated[:20*(t-1)]),
                                      202612301 + 100*seed + t-1, controls=False)
        assert diag['normal_error'] <= 1e-4
        model = old_head, variants['cell']
    return (nxt, updated, h), dict(head=h, B=B, model=model, mapping=mapping,
                                   distance=distance, training=info)


@torch.no_grad()
def freeze(p, t, P, state):
    with observe(p.model):
        post = [features(p, 0, g) for g in P]
    nxt, w, b, _ = merge(packed(p, post, post, t), state, p.R, mode='identity')
    assert torch.equal(nxt['means'][:20*(t-1)],state['means'])
    return nxt, (w.cuda().float(), b.cuda().float())


@torch.no_grad()
def infer(p, t, fitted, ids):
    if 'B' in fitted:
        stage.install(p, fitted['B'])
    with observe(p.model):
        x, y = features(p, 0, ids)
        s = linear(x.cuda().float(), *fitted['head']).cpu().numpy()
    scores = [s, s]
    if fitted.get('model') is not None:
        old, m = fitted['model']
        alt = contrast.combine(s, contrast.transform(contrast.logits(old, x), m))
        orig, pred = s.argmax(1), alt.argmax(1)
        pick = orig >= 20*(t-1)
        assert np.array_equal(pick, pred >= 20*(t-1)) and np.array_equal(orig[pick], pred[pick])
        scores[1] = alt
    return scores, y.numpy(), array(x)


def mse(u, v):
    return float(np.square(u - v).sum(1).mean())


class Monitor:
    """Evaluation only. No path from these private arrays to fitting."""
    def __init__(self):
        self.old = None

    def measure(self, t, x, y, mapping):
        cut = 20*(t-1)
        assert np.array_equal(np.unique(y), np.arange(cut+20))
        mu = np.stack([x[y == k].mean(0) for k in range(cut+20)])
        if t == 1:
            self.old, self.mu, self.birth, self.rolling, self.y = x, mu, mu, mu, y
            return None
        assert np.array_equal(self.y, y[:len(self.old)])
        assert np.all(y[len(self.old):] >= cut)
        A, b = map(array, mapping[:2])
        T, c = map(array, mapping[2:])
        ahead = self.mu @ A.T + b
        chain = self.rolling @ A.T + b
        old_x = x[:len(self.old)]
        by_age = []
        for start in range(0, cut, 20):
            g = slice(start,start+20)
            by_age.append(dict(cohort=start//20+1, age=t-1-start//20,
                               static=mse(self.birth[g], mu[g]), carry=mse(chain[g], mu[g]),
                               step=mse(ahead[g], mu[g]), last=mse(self.mu[g], mu[g])))
        result = dict(old_feature=mse(self.old,old_x),
                      old_full_residual=mse(self.old @ T.T + c,old_x),
                      old_center=mse(self.mu,mu[:cut]), old_step=mse(ahead,mu[:cut]),
                      old_static=mse(self.birth,mu[:cut]), old_carry=mse(chain,mu[:cut]),
                      by_age=by_age)
        self.birth = np.vstack([self.birth, mu[cut:]])
        self.rolling = np.vstack([chain, mu[cut:]])
        self.old, self.mu, self.y = x, mu, y
        return result


def trial(seed):
    assert seed == 0
    sq.Runner = Runner
    runners = {k:sq.load(seed) for k in ['KD', 'FF', 'Freeze']}
    active = ['FF','KD']
    monitor = {k:Monitor() for k in active}
    states = {k:(None,None,None) for k in active}
    history = {}
    train_ids, dev = set(), []
    total, steps = 0, 0
    for t in range(1,11):
        guard()
        worker.PIXELS.clear()
        started = time.monotonic()
        P, V = sq.partition(runners['FF'], seed, t)
        for k in ['KD','Freeze']:
            p = runners[k]
            assert sq.partition(p, seed, t) == (P, V)
            assert p.manifest['labels']['train'] == runners['FF'].manifest['labels']['train']
        train_ids.update(sum(P, []))
        dev.extend(sum(V, []))
        assert len(dev) == len(set(dev)) and not train_ids.intersection(dev)
        assert len(train_ids)+len(dev) == sum(len(p.ids('train',j)) for j in range(t))
        log('begin', seed, t, len(train_ids), len(dev), guard())
        fitted = {}
        for k in active:
            states[k], fitted[k] = estimate(runners[k], seed, t, P, states[k], k)
            assert int(states[k][0]['counts'].sum()) == len(train_ids)
        if t == 1:
            assert np.array_equal(fitted['KD']['B'], fitted['FF']['B'])
        else:
            frozen, fh = freeze(runners['Freeze'], t, P, frozen)
            assert int(frozen['counts'].sum()) == len(train_ids)
            fitted['Freeze'] = {'head':fh}
            total += fitted['KD']['training']['teacher_visits']
            steps += fitted['KD']['training']['optimizer_steps']
        log('learned', seed, t, guard())
        worker.PIXELS.clear()
        y = np.array([runners['FF'].manifest['labels']['train'][i] for i in dev])
        scores, diagnostics = {}, {}
        for k in active:
            pair, labels, x = infer(runners[k], t, fitted[k], dev)
            assert np.array_equal(labels, y)
            scores[k], scores[k+'_cell'] = pair
            diagnostics[k] = dict(train_feature=fitted[k]['distance'],
                                  evaluation=monitor[k].measure(t, x, y, fitted[k]['mapping']))
        if t == 1:
            scores['Freeze'] = scores['FF']
        else:
            pair, labels, _ = infer(runners['Freeze'], t, fitted['Freeze'], dev)
            assert np.array_equal(labels, y)
            scores['Freeze'] = pair[0]
        assert set(scores) == set(ORDER)
        # The existing summarizer's second reference now means KD.
        scores['FW'] = scores['KD']
        history, rows = sq.summarize(scores, y, (t-1)*20, history)
        rows.pop('FW')
        for row in rows.values():
            for old, new in [('common_w','share_kd'), ('both_kept','shared_kd_kept'), ('peer_kept','kd_kept')]:
                row[new] = row.pop(old)
        name = f'point_{seed}_{t}.json'
        ref = read(ARCHIVE/name)
        assert ref['train_sizes'] == list(map(len,P)) and ref['dev_sizes'] == list(map(len,V))
        assert ref['dev_total'] == len(dev) and ref['train_total'] == len(train_ids)
        assert ref['test_loaded'] == 0 and ref['verified'] and ref['seed'] == seed and ref['task'] == t
        for k in ['FF', 'FF_cell']:
            src = ref['rows'][k]
            for a, v in src.items():
                if a not in ('common_w', 'both_kept', 'peer_kept'):
                    assert rows[k][a] == v, ('replay mismatch',k,t,a)
        for k in active:
            assert runners[k].sent == ref['rrs_bytes']
            sq.commit(runners[k], t, fitted[k]['B'], *states[k][:2])
        if t == 1:
            assert all(row == rows['FF'] for row in rows.values())
            frozen = states['FF'][0]
            fixed = runners['Freeze'].model.backbone
            fixed.load_state_dict(runners['FF'].model.backbone.state_dict(), strict=True)
            fixed.eval().requires_grad_(False)
        assert all(p.accesses['test_loaded']==0 for p in runners.values())
        doc = dict(seed=seed,task=t,train_sizes=list(map(len,P)),dev_sizes=list(map(len,V)),
                   dev_total=len(dev),train_total=len(train_ids),training=fitted['KD']['training'],
                   test_loaded=0,rrs_bytes=runners['KD'].sent,rows=rows,diagnostics=diagnostics,
                   verified=True, matched=True)
        if (ROOT/name).is_file():
            assert read(ROOT/name) == doc, ('recovery mismatch',t)
        else:
            save(name, doc)
        log('point',seed,t,[(a,rows[a]['hits']) for a in ORDER],round(time.monotonic()-started),guard())
        del scores, y, x, fitted
        gc.collect()
    assert len(train_ids)==19330 and len(dev)==4670
    assert total==25*(len(train_ids)-read(ROOT/f'point_{seed}_1.json')['train_total'])
    assert all(runners[k].s['history'].committed==set(range(10)) for k in active)
    save(f'end_{seed}.json', dict(train=len(train_ids),dev=len(dev),seed=seed,committed=list(range(10)),
                                 teacher_visits=total,steps=steps,test_loaded=0))


if __name__ == '__main__':
    assert torch.cuda.device_count()==1 and ARCHIVE.resolve()!=ROOT.resolve()
    assert read(ARCHIVE/'complete.json')['points']==30
    setup()
    log('ready',torch.cuda.get_device_name(),guard())
    trial(0)
    save('complete.json',dict(points=10,used=guard(),peak=torch.cuda.max_memory_allocated()))
    log('complete')
