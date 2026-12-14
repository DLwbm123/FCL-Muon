"""Continuous training from a read-only T1. The only change is the 24 B aggregates."""
import csv
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from fcl.checkpoint import restore_rng
from research.head_regmean.pilot import observe
from research.rrs_compression import pilot as codec
from research.stat_ablation.oat_oracle import accuracy
from research.stat_ablation.runtime import build,setup
from research.adamw_t10.storage import write
from reports.adamw_equal_spectrum_20261207.run import Pilot,selfcheck
from reports.client_ssb_t10_20261206.run import net_step
from safety import guard,ROOT
from matrix import fuse,check


def log(*a):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*a,flush=True)


def controls(seed):
    with (ROOT/'control.csv').open() as f:
        rows={int(r['stage']):r for r in csv.DictReader(f)
              if int(r['seed'])==seed and r['basis']=='rrs' and r['arm']=='equal'}
    assert len(rows)==10
    return rows


def anchor(seed):
    return Path(os.environ['BASE'+str(seed)])


def folder(seed):
    return Path(os.environ['PATH'+str(2+seed)])


def archive_checks(seed):
    ref=controls(seed)
    assert (anchor(seed)/'src/runs/rrs_shared/T1.pt').is_file()
    for t in range(2,11):
        x=json.loads((folder(seed)/f'stage{t:02}.json').read_text())
        assert x['seed']==seed and x.get('task',x.get('stage'))==t
        c=x['equal'] if seed<2 else x['counts']
        assert all(int(ref[t][k])==v for k,v in c.items())
        factors=folder(seed)/f'factors_{t:02}.pt'
        assert factors.is_file() and factors.stat().st_size>0
    return ref


class Continuous(Pilot):
    def budget(self):
        super().budget()
        if time.time()>=self.clock['deadline']-180:
            raise TimeoutError('stage time reserve')

    def aggregate_rrs_client(self,totals,statistics,client):
        # Observe only the decoded upload used in the original RRS addition.
        original=codec.decode
        names=iter(statistics)
        n=len(self.ids('train',self.s['task'],client))*self.model.backbone.patch_embed.num_patches
        assert n>0 and len(self.token_count)==client
        assert all(a.tokens==n for a in self.model.adapters.values())
        self.token_count.append(n)
        def retain(packet):
            name=next(names)
            data,rec=original(packet)
            assert rec['rank']==64 and rec['version']==1
            assert len(self.decoded[name])==client
            self.decoded[name].append(data.numpy())
            return data,rec
        with patch.object(codec,'decode',retain):
            super().aggregate_rrs_client(totals,statistics,client)
        assert next(names,None) is None

    def initialize_task(self):
        self.decoded={k:[] for k in self.model.adapters}
        self.token_count=[]
        super().initialize_task()
        s=self.s
        t=s['task']+1
        assert len(self.token_count)==10 and self._rrs_support is None
        assert self.token_count==[n*self.model.backbone.patch_embed.num_patches
                                 for n in s['route_records'][-1]['split']['support_sizes']]
        prior=sum(v['samples'] for v in s['stats_records']
                  if v['kind']=='RRS' and v['task']<t-1)
        assert prior>0
        past_tokens=prior*self.model.backbone.patch_embed.num_patches
        first=None
        if t==2:
            first=torch.load(folder(self.cfg['seed'])/'factors_02.pt',
                             map_location='cpu',weights_only=True)['layers']
        cm,hm=[],[]
        for name,a in self.model.adapters.items():
            grams=np.stack(self.decoded.pop(name))
            assert np.allclose(grams.sum(0),s['pending'][name].numpy(),atol=1e-9,rtol=1e-9)
            if first is not None:
                assert torch.equal(first[name][0],a.A.detach().cpu()), 'T2 basis mismatch'
            basis=a.A.detach().cpu().double().numpy()
            c=(basis@grams@basis.T)/np.asarray(self.token_count)[:,None,None]
            h=(basis@s['history'].raw[name].double().cpu().numpy()@basis.T)/past_tokens
            cm.append((c+c.swapaxes(1,2))*.5)
            hm.append((h+h.T)*.5)
        del self.decoded
        s.update(current_grams=torch.from_numpy(np.stack(cm)),past_grams=torch.from_numpy(np.stack(hm)),
                 local_values=[],support_tokens=self.token_count,past_tokens=past_tokens)
        log('initialized', self.cfg['seed'],t,sum(self.token_count),past_tokens,guard())

    def local_gram(self,k):
        assert len(self.s['local_values'])==k
        self.s['local_values'].append(torch.stack([b.detach().cpu() for b in self.model.b_parameters()]))
        return super().local_gram(k)

    def fuse(self):
        guard()
        s=self.s
        t,r=s['task']+1,s['round']+1
        assert len(s['local_values'])==10 and len(s['sizes'])==10
        assert s['sizes']==[len(self.ids('train',s['task'],i)) for i in range(10)]
        origin=torch.stack([b.detach().cpu() for b in self.model.b_parameters()]).numpy()
        local=torch.stack(s['local_values']).numpy()
        basis=torch.stack([a.A.detach().cpu() for a in self.model.adapters.values()]).double().numpy()
        server,summary,blocks=fuse(origin,local,torch.stack(s['agg_B']).numpy(),s['sizes'],
                                   s['current_grams'].numpy(),s['past_grams'].numpy(),basis)
        s['agg_B']=list(torch.from_numpy(server).unbind())
        s['local_values']=[]
        super().fuse()
        assert all(torch.equal(x.detach().cpu(),y) for x,y in
                   zip(self.model.b_parameters(),torch.from_numpy(server),strict=True))
        rec=dict(seed=self.cfg['seed'],stage=t,round=r,n=sum(map(len,self.manifest['partitions']['train'][t-1])),
                 support_tokens=sum(s['support_tokens']),history_tokens=s['past_tokens'],**summary)
        s['trajectory'][(t,r)]=rec
        write(self.out,self.out/f'round{t:02}_{r}.json',dict(summary=rec,blocks=blocks))
        log('applied',self.cfg['seed'],t,r,round(summary['step_W'],6),
            round(summary['step_F'],6),summary['min_rank'],guard())


def start(seed,lane):
    source=anchor(seed)
    os.environ['STUDY_ROOT']=str(source)
    clock=json.loads((ROOT/'clock.json').read_text())
    p=build(clock,pilot_class=Continuous)
    cfg=p.cfg
    assert cfg['seed']==seed and cfg['dataset']=='seq-imagenetr' and cfg['alpha']==.05
    assert cfg['rrs_compression']['mode']=='lowrank_diag' and cfg['rrs_compression']['rank']==64
    assert cfg['route']['mode']=='rrs' and cfg['route']['optimizer']=='adamw' and cfg['route']['split_seed']==76103
    assert cfg['task_end_statistics'] and not cfg['retain_task_checkpoints']
    assert all(k not in cfg for k in ('server_ssb','server_round2'))
    assert [cfg[k] for k in ['tasks','cpt','clients','epochs','rounds','rank','batch','lr','head_rank']]==[10,20,10,5,5,32,16,.0002,64]
    p.out=lane
    os.environ['STUDY_ROOT']=str(lane)
    identity=dict(p.identity)
    p.identity['method']='paired_20261214'
    if (lane/'latest.pt').exists():
        p.restore()
        return p
    cp=torch.load(source/'src/runs/rrs_shared/T1.pt',map_location='cpu',weights_only=False)
    assert cp['identity']==identity and cp['config']==cfg
    p.model.add_head(20)
    p.model.load_state_dict(cp['model'],strict=True)
    for k,a in p.model.adapters.items():
        a.merged=cp['merged_flags'][k]
        assert a.merged
    s=p.s=cp['state']
    assert (s['task'],s['phase'],s['merges'])==(1,'task_start',[0])
    cm=torch.tensor(s['stages'][0]['branch_readouts']['full']['confusion'])
    c=dict(accuracy(cm,20),old_within_hits=0,old_to_new=0,new_to_old=0)
    s.update(weight_steps={},oat_means=s['stat_branches']['full']['means'],scores={1:c},trajectory={})
    restore_rng(cp['rng'])
    del cp
    p.save()
    return p


def record(p,t,ref):
    s=p.s
    c=s['scores'][t]
    assert all(c[k]==int(ref[t][k]) for k in ('samples','new_n','old_n'))
    if t==1:
        assert all(c[k]==int(ref[t][k]) for k in c)
        log('shared start',p.cfg['seed'],c['hits'])
        return
    visits=[v for v in s['training_records'] if v['task']==t-1]
    groups=p.manifest['partitions']['train'][t-1]
    n=sum(v['visited'] for v in visits)
    steps=sum(v['steps'] for v in visits)
    assert len(visits)==50 and n==25*sum(map(len,groups))
    assert steps==25*sum(math.ceil(len(g)/16) for g in groups)==int(ref[t]['local_steps'])
    w=s['weight_steps'][t]
    assert w['n']==steps and w['matrices']==steps*24
    assert len(s['merges'])==t and all((t,i) in s['trajectory'] for i in range(1,6))
    assert s['history'].committed==set(range(t))
    row=dict(seed=p.cfg['seed'],stage=t,counts=c,steps=w,communication=s['communication'],
             samples_seen=n,optimizer_steps=steps,net=net_step(p.out/f'factors_{t:02}.pt'),
             peak_bytes=torch.cuda.max_memory_allocated(),reloaded=True)
    write(p.out,p.out/f'stage{t:02}.json',row)
    log('verified',p.cfg['seed'],t,c['hits'],c['old_hits'],c['new_hits'],steps,guard())


def main():
    seed=int(os.environ['RUN_SEED'])
    assert seed in (0,1,2)
    guard()
    setup()
    check()
    selfcheck()
    assert torch.cuda.device_count()==1 and 'PRO 5000' in torch.cuda.get_device_name(0)
    lane=ROOT/str(seed)
    lane.mkdir(exist_ok=True)
    ref=archive_checks(seed)
    p=start(seed,lane)
    log('loaded',seed,p.s['task'],p.s['phase'],guard())
    if p.s['phase'] in ('task_start','complete') and not (lane/f"stage{p.s['task']:02}.json").exists():
        record(p,p.s['task'],ref)
    while p.s['phase']!='complete':
        phase=p.s['phase']
        t=p.s['task']+1
        if phase in ('task_start','round_start','ready_evaluation','committed'):
            guard()
        if phase=='ready_evaluation':
            with observe(p.model):
                p.s['scores'][t]=p.score()
        p.step()
        if phase=='committed':
            p.restore()
            record(p,t,ref)
    assert set(p.s['scores'])==set(range(1,11)) and len(p.s['trajectory'])==45
    log('complete',seed,guard())


if __name__=='__main__':
    main()
