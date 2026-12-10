"""Matched CIFAR protocol. Import VLT and CPN from the pinned upstream checkout."""
import json
import math
import os
import time
from pathlib import Path
from unittest.mock import patch

import torch
import timm
import VLT
from CPN import DCE
from safetensors.torch import load_file
from fcl.checkpoint import restore_rng, rng_state
from fcl.data import load_raw, loader, transforms
from research.adamw_t10.storage import write, save
from research.stat_ablation.runtime import setup, validate
from research.stat_ablation.oat_oracle import accuracy


def factor(model, kind, side, stage):
    bank = model.encoder.blocks[0].attn.qkv
    return getattr(bank, f'linear_{kind}_{side}_{stage}').weight


def local(model, active, stage, raw, indices, aug, lr_scale):
    opt = torch.optim.Adam([dict(params=[p], lr=(.002 if name.startswith('centers.') else .00001)*lr_scale)
                            for name, p in active.items()], weight_decay=.00001)
    features = torch.zeros(10, 768, dtype=torch.double)
    counts = torch.zeros(10, dtype=torch.long)
    steps = 0
    model.train()
    for _ in range(5):
        for x, y in loader(raw, indices, 64, shuffle=True):
            x = aug(x.cuda())
            _, z, dist, _, _ = model(x)
            _, loss = DCE(y.cuda(), dist)
            for side in ('q', 'v'):
                a = factor(model, 'a', side, stage)
                loss = loss + .01 * a.abs().sum()
                for previous in range(stage):
                    old = factor(model, 'a', side, previous).detach()
                    loss = loss + .5 * (old @ a.T).abs().sum()
            if not torch.isfinite(loss):
                raise ArithmeticError('nonfinite local loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
            features.index_add_(0, y % 10, z.detach().cpu().double())
            counts += torch.bincount(y % 10, minlength=10)
    return ({k: v.detach().cpu().clone() for k, v in active.items()},
            features / counts.clamp_min(1)[:, None], counts, steps)


@torch.no_grad()
def aggregate(active, records, sizes):
    wire = 0
    for name, p in active.items():
        values = torch.stack([r[0][name] for r in records])
        weights = torch.tensor(sizes, dtype=torch.double)
        if name.startswith('centers.'):
            c = int(name.split('.')[-1]) % 10
            means = torch.stack([r[1][c] for r in records if r[2][c] > 0])
            inv = torch.cdist(values.flatten(1).double(), means).sum(1).clamp_min(1e-15).reciprocal()
            weights = torch.softmax((inv-inv.min())/(inv.max()-inv.min()).clamp_min(1e-15)/.2, dim=0)
        weights /= weights.sum()
        p.copy_(torch.einsum('k,k...->...', weights.float(), values))
        wire += 2*len(sizes)*p.numel()*4
    wire += sum(int((r[2]>0).sum())*768*4 for r in records)
    return wire


@torch.no_grad()
def evaluate(model, t, raw, parts, aug):
    # Deploy paper Eq. 6, which sums each factor before evaluating its product.
    model.eval()
    model.switch_lora(t)
    saved = []
    for kind in ('a', 'b'):
        for side in ('q','v'):
            p = factor(model, kind, side, t)
            saved.append((p, p.clone()))
            p.copy_(torch.stack([factor(model,kind,side,i) for i in range(t+1)]).sum(0))
    n = (t+1)*10
    cm = torch.zeros(n,n,dtype=torch.long)
    within = 0
    try:
        for groups in parts[:t+1]:
            for x,y in loader(raw, sum(groups,[]), 64):
                scores = -model(aug(x.cuda()))[2][:,:n].cpu()
                cm += torch.bincount(y*n+scores.argmax(1),minlength=n*n).reshape(n,n)
                if t:
                    old = y<t*10
                    within += int((scores[old,:t*10].argmax(1)==y[old]).sum())
    finally:
        for p,v in saved:
            p.copy_(v)
    return dict(accuracy(cm,10),old_within_hits=within,old_to_new=int(cm[:-10,-10:].sum()),
                new_to_old=int(cm[-10:,:-10].sum()))


def main():
    setup()
    root,f = validate()
    cfg = f['config']
    assert cfg['rounds']==cfg['epochs']==5 and cfg['cpt']==10 and cfg['seed']==1
    torch.manual_seed(1)
    import random
    import numpy as np
    random.seed(1)
    np.random.seed(1)
    def backbone(name, **kwargs):
        model = timm.create_model(name, **kwargs)
        weights = {k:v for k,v in load_file(f['weights']['path']).items() if not k.startswith('head.')}
        bad = model.load_state_dict(weights,strict=False)
        assert set(bad.missing_keys) == {'head.weight','head.bias'} and not bad.unexpected_keys
        return model
    with patch.object(VLT, 'create_model', backbone):
        model = VLT.VLT(cfg['backbone'],num_classes=100,r=4,lora_layer=[0],pretrained=False).cuda()
    records = {k:p for k,p in model.named_parameters() if 'linear_' in k or k.startswith('centers.')}
    manifest = json.loads((root/'src/manifests'/f.get('manifest_name','seed0.json')).read_text())
    raw,_,_ = load_raw(cfg['dataset'],root/'src/data',False)
    assert all(d.targets==manifest['labels'][s] for d,s in zip(raw,('train','test')))
    aug,test = [tf.cuda() for tf in transforms()]
    lane=Path.cwd()
    first=0
    if (lane/'latest.pt').exists():
        ck=torch.load(lane/'latest.pt',map_location='cpu',weights_only=False)
        with torch.no_grad():
            for name,p in records.items():
                p.copy_(ck['state'][name])
        restore_rng(ck['rng'])
        first=ck['stage']
        write(lane,lane/f'stage{first:02}.json',ck['row'])
    for t in range(first,int(os.environ['CAP'])):
        start=time.time()
        model.switch_lora(t)
        model.centers_initial((10*t,10*(t+1)))
        active={k:p for k,p in records.items() if
                (k.startswith('centers.') and int(k.split('.')[1])//10==t)
                or (not k.startswith('centers.') and k.endswith(f'_{t}.weight'))}
        assert len(active)==14
        for name,p in model.named_parameters():
            p.requires_grad_(name in active)
        steps=visits=wire=0
        groups=manifest['partitions']['train'][t]
        for rnd in range(5):
            initial={k:p.detach().clone() for k,p in active.items()}
            local_records=[]
            scale=1.0 if rnd==0 else .5*(1+math.cos((rnd-1)*math.pi/5))
            for group in groups:
                with torch.no_grad():
                    for k,p in active.items():
                        p.copy_(initial[k])
                local_records.append(local(model,active,t,raw[0],group,aug,scale))
            steps+=sum(r[3] for r in local_records)
            visits+=sum(int(r[2].sum()) for r in local_records)
            wire+=aggregate(active,local_records,[len(g) for g in groups])
            print('round', t+1, rnd+1, steps, flush=True)
        assert visits==25*sum(map(len,groups)) and steps==25*sum(math.ceil(len(g)/64) for g in groups)
        counts=evaluate(model,t,raw[1],manifest['partitions']['test'],test)
        row=dict(stage=t+1,seed=1,condition='cifar',arm='pilora',counts=counts,local_steps=steps,
                 visits=visits,seconds=time.time()-start,communication={'stage_active_payload_bytes':wire})
        save(lane,lane/'latest.pt',dict(stage=t+1,rng=rng_state(),row=row,
                                        state={k:p.detach().cpu() for k,p in records.items()}))
        write(lane,lane/f'stage{t+1:02}.json',row)
        print('completed',t+1,flush=True)


if __name__=='__main__':
    main()
