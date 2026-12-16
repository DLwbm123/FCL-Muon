"""Independent round-one forks. Restore the untouched archive between tasks."""
import csv
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
import worker
from limits import ROOT,guard
from steps import InputStep, measurements
from fcl.checkpoint import rng_state, restore_rng, atomic_save
from research.head_regmean.pilot import observe
from research.rrs_compression.codec import encode, decode
from research.route_compare_20261102.pilot import split_support_query
from research.stat_ablation.runtime import build
from research.stat_ablation.oat_oracle import train_features, features
from research.stat_ablation.oat_replay import packed
from reports.adamw_equal_spectrum_20261207.run import Pilot

STAGES = (4,7,9)
SEEDS = (0,1,2)


def log(*args):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*args,flush=True)


def dump(path,rows):
    assert rows and all(r.keys()==rows[0].keys() for r in rows)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def reset(seed,t):
    n = 202612160+seed*100+t
    np.random.seed(n)
    random.seed(n)
    torch.manual_seed(n)
    return n


def factor(seed,t):
    return worker.paths(('ir','rrs',seed,'equal'),t)


class Runner(Pilot):
    def save(self):
        pass

    def event(self,kind,**values):
        pass

    def evaluate(self,*args,**kwargs):
        raise RuntimeError('no implicit evaluation')

    def adapter_optimizer(self,parameters,state):
        assert self.s['task']+1 in STAGES and self.s['round']==0
        return InputStep(parameters,self)

    def aggregate_rrs_client(self,totals,statistics,client):
        n = len(self.ids('train',self.s['task'],client))*self.model.backbone.patch_embed.num_patches
        assert n>0 and all(a.tokens==n for a in self.model.adapters.values())
        self.tokens.append(n)
        for name,stat in statistics.items():
            self.budget()
            packet = encode(stat,rank=64,mode='lowrank_diag')
            decoded,_ = decode(packet)
            totals[name] += decoded
            if self.keep:
                self.packets.setdefault(name,[]).append(decoded)

    def step(self):
        assert self.s['task']+1 in STAGES and self.s['round']==0
        assert self.s['phase'] in ('round_start','clients','local_done')
        assert self._rrs_support is not None
        return super().step()


def split(p,t):
    s,v = split_support_query(p.manifest,t-1,10,20,76103)
    ids = [j for group in (s,v) for g in group for j in g]
    assert sorted(ids)==sorted(p.ids('train',t-1)) and len(set(ids))==len(ids)
    assert sum(map(len,s))==p.s['stats_records'][-1]['samples']
    assert min(map(len,s))>0 and min(map(len,v))>0
    assert p.tokens==[len(g)*p.model.backbone.patch_embed.num_patches for g in s]
    for group in (s,v):
        labels = {p.manifest['labels']['train'][j] for g in group for j in g}
        assert labels==set(range(20*(t-1),20*t))
    return s,v


@torch.no_grad()
def moments(p,seed,t):
    layers = []
    sizes = torch.tensor(p.tokens,dtype=torch.float64)
    for name,a in p.model.adapters.items():
        raw = torch.stack(p.packets.pop(name))
        assert torch.allclose(raw.sum(0),p.s['pending'][name],atol=1.e-9,rtol=1.e-10)
        A = a.A.cpu().double()
        x = (A @ raw @ A.T)/sizes[:,None,None]
        layers.append(.5*(x+x.mT))
    local = torch.stack(layers,dim=1).repeat_interleave(2,1)
    assert local.shape==(10,24,32,32)
    pool = (local*sizes[:,None,None,None]).sum(0)/sizes.sum()
    gen = np.random.default_rng(202612160+100*seed+t)
    perm = gen.permutation(10)
    while (perm==np.arange(10)).any():
        perm = gen.permutation(10)
    p.metrics = dict(W=local.cuda(),P=pool.cuda().expand_as(local),X=local[perm].cuda())
    p.perm = perm.tolist()


def holdout(p,groups):
    out = []
    with observe(p.model):
        for ids in groups:
            assert all(not b.count_nonzero() for b in p.model.b_parameters())
            try:
                for a in p.model.adapters.values():
                    a.tokens = 0
                    a.stat = torch.zeros(768,768,dtype=torch.double,device=p.device)
                    a.collect = True
                features(p,0,ids)
                projected = []
                for a in p.model.adapters.values():
                    assert a.tokens==len(ids)*p.model.backbone.patch_embed.num_patches
                    b = a.A.double()
                    x = b @ a.stat @ b.T / a.tokens
                    projected.append(.5*(x+x.T))
                out.append(torch.stack(projected).repeat_interleave(2,0))
            finally:
                for a in p.model.adapters.values():
                    a.collect = False
                    a.stat = None
    return torch.stack(out)


def fork(p,seed,t,s,v,mode):
    """Run a complete paired first round. Preserve identical initial head and RNG."""
    p.logs = []
    p.mode = mode
    reset(seed,t)
    head = p.model.rows[-1].detach().cpu().clone()
    basis = torch.stack([a.A for a in p.model.adapters.values()]).cpu()
    # The inherited pilot always creates the same shuffled loader, scheduler,
    # per-client AdamW and training head. Only adapter_optimizer differs.
    records,_,end = train(p,s,head,rng_state())
    assert p.s['round']==1
    summary,blocks = measurements(p,records)
    snap = dict(seed=seed,stage=t,mode=mode,head=head,A=basis,
                B=torch.stack(list(p.model.b_parameters())).detach().cpu(),
                cuda=end['cuda'][0],cpu=end['torch'],
                sizes=torch.tensor(list(map(len,s))))
    assert torch.isfinite(snap['B']).all()
    if mode!='E':
        base = recover(seed,t,'E')
        for field in ('head','A','cuda','cpu','sizes'):
            assert torch.equal(snap[field],base[field]),(field,seed,t,mode)
    tag = f'{seed}_{t}_{mode}'
    key = dict(seed=seed,stage=t,trajectory=mode)
    rows = [dict(**key,support=len(s[r['slot']]),val=len(v[r['slot']]),
                 other_slot=p.perm[r['slot']],**r) for r in summary]
    dump(ROOT/f'steps_{tag}.csv',rows)
    if mode=='E':
        dump(ROOT/f'blocks_{tag}.csv',[dict(**key,**row) for row in blocks])
    guard()
    atomic_save(snap,ROOT/f'point_{tag}.pt')
    log('saved',tag,len(rows),sum(r['steps'] for r in records),'peak',torch.cuda.max_memory_allocated(),guard())


def recover(seed,t,mode):
    tag = f'{seed}_{t}_{mode}'
    path = ROOT/f'point_{tag}.pt'
    if not path.exists():
        return None
    snap = torch.load(path,map_location='cpu',weights_only=True)
    assert (snap['seed'],snap['stage'],snap['mode'])==(seed,t,mode)
    assert snap['B'].shape==(24,768,32) and snap['A'].shape==(12,32,768)
    assert len(read(ROOT/f'steps_{tag}.csv'))==(40 if mode=='E' else 10)
    if mode=='E':
        assert len(read(ROOT/f'blocks_{tag}.csv'))==960
    return snap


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
    stats = sum(len(steps) for _,_,steps in p.logs)
    assert len(records) == 10 and stats == sum(r['steps'] for r in records)
    for k, (r, group) in enumerate(zip(records, support)):
        assert r['client'] == k and r['visited'] == len(group)*5 and r['round'] == 0
        assert r['steps'] == ((len(group)+15)//16)*5
    return records, stats, rng_state()


def load(seed):
    source = Path(os.environ[f'BASE{seed}'])
    os.environ.update(STUDY_ROOT=str(source))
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
    state, centers, _ = worker.actual(packets, pre, post, state, centers, 20)
    assert int(state['counts'].sum()) == sum(len(p.ids('train', j)) for j in range(t))
    for a in p.model.adapters.values():
        a.merge()
    p.s['history'].commit(t-1, p.s.pop('pending'))
    return state, centers


def verify_end(p, state, centers, seed):
    final = torch.load(factor(seed, 10).with_name('latest.pt'), map_location='cpu',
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
    return dict(seed=seed, qkv_max_abs=base, history_rel=hist, center_max_abs=mu,
                scatter_rel=scatter, **p.accesses)
