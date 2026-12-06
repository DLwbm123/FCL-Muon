"""Six independent endpoint comparisons; no model gradient or optimizer."""
import csv
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from geometry import factor, location, pilot
from rotations import operators
from fcl.adapter_factors import install_factors
from research.stat_ablation.oat import lda
from research.stat_ablation.oat_oracle import train_features, test_features
from research.stat_ablation.oat_replay import packed
from research.stat_ablation.statistics import merge
from research.transfer_validation.frozen_stage import restore_model
from reports.transport_width_20261206.replay import choose_weights, fit


def scores(z,y,w,b,cut):
    logits=F.linear(z.cuda(),w.float().cuda(),b.float().cuda()).cpu()
    pred=logits.argmax(1)
    old=y<cut
    oh=int(((pred==y)&old).sum())
    nh=int(((pred==y)&~old).sum())
    within=int((logits[old,:cut].argmax(1)==y[old]).sum())
    on=int(old.sum())
    nn=len(y)-on
    return dict(old_n=on,new_n=nn,old_hits=oh,new_hits=nh,
                all_pct=100*(oh+nh)/len(y),old_pct=100*oh/on,new_pct=100*nh/nn,
                old_within_hits=within,old_within_pct=100*within/on,
                old_to_new=int(((pred>=cut)&old).sum()),new_to_old=int(((pred<cut)&~old).sum()))


def old_truth(p,t):
    rows=[]
    for j in range(1,t):
        pairs=train_features(p,j)
        z,y=(torch.cat(column) for column in zip(*pairs))
        rows.extend([z[y==i].double().mean(0) for i in range(20*(j-1),20*j)])
    return torch.stack(rows)


def readouts(p,t,data,packets,current,prior,prior_oat,basis):
    state,w,b,_=merge(packets,prior,p.R,mode="full")
    if t==1:
        oat=state["means"]
    else:
        pairs=[]
        for (x,y),(z,actual) in zip(data["older"],current,strict=True):
            assert torch.equal(y,actual)
            pairs.append((x.double(),z.double()-x.double()))
        weights,band,_=choose_weights(pairs,prior)
        transform,offset=fit(pairs,basis,None if math.isinf(band) else weights)[0][64]
        oat=torch.cat((prior_oat@transform.T+offset,state["means"][-20:]))
    _,ow,ob=lda(oat,state["scatter"],state["counts"].sum())
    return state,oat,{"Full":(w,b,state["means"]),"OAT64":(ow,ob,oat)}


def dump(name,value):
    tmp=Path(name+'.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False))
    tmp.replace(name)


@torch.no_grad()
def main():
    cache=Path(os.environ["CACHE"])
    p=pilot()
    seed=p.cfg["seed"]
    archive=json.loads((cache/"V0.json").read_text())
    with Path(os.environ['WIDTH_CSV']).open() as stream:
        baseline={int(r['task']):r for r in csv.DictReader(stream) if int(r['seed'])==seed and r['arm']=='oat64'}
    assert archive["seed"]==seed and archive["mode"]=="A0"
    restore_model(p,location()/"T1.pt")
    prior=prior_oat=None
    from reports.transport_width_20261206.replay import nested_basis
    basis=nested_basis()
    assert torch.equal(p.R,basis[:,:64])
    for t in range(1,11):
        data=torch.load(cache/f"cache{t:02d}.pt",map_location='cpu',mmap=True,weights_only=True)
        hist,hist_oat,_=readouts(p,t,data,data['packets'],data['groups'][-1],prior,prior_oat,basis)
        if t>1:
            fac=factor(t)
            install_factors(p.model,fac,t)
        if t in (3,5,10):
            metric=torch.load(f'metric{t}.pt',weights_only=True)
            records=[]
            rotations={}
            for i,layer in fac['layers'].items():
                guided,rand,rec=operators(layer,metric[i],600000+seed*10000+t*100+int(i))
                rotations[i]={'guided':guided,'random':rand}
                records.append(dict(seed=seed,stage=t,layer=i,**rec))
            gain=1-sum(r['guided_energy'] for r in records)/sum(r['base'] for r in records)
            dump(f"layers{t}.json",records)
            print("Space",t,gain,flush=True)
            result=[]
            if gain>=.01:
                precision=lda(data['truth']['means'],data['truth']['scatter'],data['truth']['counts'].sum())[0]
                for arm in ('fedavg','guided','random'):
                    for i,adapter in p.model.adapters.items():
                        _,q,v=fac['layers'][i]
                        for source,dest in [(q,adapter.Bq),(v,adapter.Bv)]:
                            dest.copy_(source if arm=='fedavg' else (source.double()@rotations[i][arm]).float())
                    current=train_features(p,t)
                    packets=packed(p,data['older'],current,t)
                    z,y=test_features(p,t)
                    assert torch.equal(y,data['test'][1])
                    _,_,heads=readouts(p,t,data,packets,current,prior,prior_oat,basis)
                    truth=old_truth(p,t)
                    for mode,(w,b,m) in heads.items():
                        row=scores(z,y,w,b,20*(t-1))
                        if arm=='fedavg':
                            ref=archive["stages"][t-1]["readouts"]["full"] if mode=='Full' else baseline[t]
                            for key in ('old_hits','new_hits','old_n','new_n'):
                                assert row[key]==int(ref[key]),(t,mode,key,row[key],ref[key])
                        delta=m[:-20]-truth
                        error=float(((delta@precision*delta).sum(1).clamp_min(0)).sqrt().mean())
                        result.append(dict(seed=seed,stage=t,arm=arm,readout=mode,center_md=error,**row))
                    print("Scored",t,arm,flush=True)
                for i,a in p.model.adapters.items():
                    a.Bq.copy_(fac['layers'][i][1])
                    a.Bv.copy_(fac['layers'][i][2])
            dump(f"endpoint{t}.json",dict(seed=seed,stage=t,energy_reduction=gain,rows=result))
        if t>1:
            for a in p.model.adapters.values():
                a.merge()
        prior,prior_oat=hist,hist_oat
    print("Complete",flush=True)


if __name__=="__main__":
    main()
