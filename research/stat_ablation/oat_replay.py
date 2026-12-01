"""Recover every encoder from verified factors, then replay V0 and V1."""

import math
import os
from pathlib import Path
import random
from statistics import mean

import torch

from fcl.adapter_factors import install_factors
from research.adamw_t10.storage import allocated,save,write
from research.stat_ablation.oat import fit_grid,lda,local_sums,select_bandwidth
from research.stat_ablation.oat_backfill import read
from research.stat_ablation.oat_oracle import accuracy,collect_full,dense_packets,dense_stats,features,oracle,test_matrix,train_features
from research.stat_ablation.runtime import build,setup
from research.stat_ablation.statistics import local_packet,merge


def scores(z,y,head,cpt):
    return accuracy(test_matrix(z,y,*head),cpt)


def packed(pilot, older, current, task):
    cpt=pilot.cfg["cpt"]
    packets=[]
    for (z0, y0),(z,y) in zip(older,current,strict=True):
        if not torch.equal(y0,y):
            raise ValueError("Paired features have different labels")
        packets.append(local_packet(z0,z,y-(task-1)*cpt,cpt,pilot.R,pilot.cfg["head_rank"])[0])
    return packets


def score_aia(rows, mode):
    return 100*mean(r[mode]["hits"]/r[mode]["samples"] for r in rows)


def sampler(pilot,split,ids,data,rng):
    batch=pilot.cfg["batch"]
    x,y=data
    start=rng.randrange((len(x)+batch-1)//batch)*batch
    fresh=features(pilot,split,ids[start:start+batch])
    if not torch.equal(x[start:start+batch],fresh[0]) or not torch.equal(y[start:start+batch],fresh[1]):
        raise ArithmeticError("C1: feature cache differs from a fresh forward")


@torch.inference_mode()
def extract():
    setup()
    root=Path(os.environ["COHORT_ROOT"])
    out=Path(os.environ["RUN_DIR"])
    job=read(out/"job.json")
    audit=read(Path(job["audit"])/"AUDIT.json")
    tasks=job["tasks"]
    if audit["status"]!="completed" or audit["tasks"]!=tasks or any(a["max_abs"]!=0 for a in audit["anchors"]):
        raise ValueError("A verified factor archive is required")
    p=build(read(root/"clock.json"))
    archive=read(Path(job["source"])/f"src/reports/rrs_shared/T{tasks}.json")
    rng=random.Random(409+p.cfg["seed"])
    cpt=p.cfg["cpt"]
    states={m:None for m in ("identity","translation","full","mean_only")}
    stages=[]
    dense_state=None
    train_dir=Path(job["train"])/"src/runs/rrs_shared"
    for t in range(1,tasks+1):
        p.budget()
        if allocated(root)>18_000_000_000:
            raise RuntimeError("Original study storage reserve")
        older=train_features(p,t) if t>1 else None
        factors=torch.load(train_dir/f"factors_{t:02d}.pt",map_location="cpu",weights_only=True)
        install_factors(p.model,factors,t)
        groups=[train_features(p,i) for i in range(1,t+1)]
        current=groups[-1]
        ids=[g for g in p.manifest["partitions"]["train"][t-1] if g]
        j=rng.randrange(len(ids))
        sampler(p,0,ids[j],current[j],rng)
        packets=packed(p,older or current,current,t)
        test=[features(p,1,p.ids("test",i)) for i in range(t)]
        j=rng.randrange(t)
        sampler(p,1,p.ids("test",j),test[j],rng)
        z,y=(torch.cat(xs) for xs in zip(*test,strict=True))
        row,checks={},{}
        for mode,old in states.items():
            states[mode],w,b,_=merge(packets,old,p.R,mode=mode)
            certificate=collect_full(z,y,(w,b),archive["stages"][t-1]["branch_readouts"][mode],cpt)
            checks[mode]={k:v for k,v in certificate.items() if k!="accuracy"}
            row[mode]=certificate["accuracy"]
        plain=dense_packets(packets,current,(t-1)*cpt,cpt)
        dense_state,dw,db,_=merge(plain,dense_state,p.R,mode="full")
        full=states["full"]
        if any(not torch.equal(full[k],dense_state[k]) for k in ("counts","means")):
            raise ArithmeticError("Dense Full changed the original learned mean transport or class counts")
        row["full_dense"]=scores(z,y,(dw,db),cpt)
        truth,rank_oracle,heads=oracle(p,groups,matched_dense=True)
        for name,estimate in (("oracle_mean",full),("oracle_mean_dense",dense_state)):
            hybrid=torch.cat((rank_oracle["means"][:-cpt],estimate["means"][-cpt:]))
            _,w,b=lda(hybrid,estimate["scatter"],estimate["counts"].sum())
            heads[name]=(w,b)
        for mode,head in heads.items():
            row[mode]=scores(z,y,head,cpt)
        if t==1 and (row["full"]!=row["oracle_rank64"] or row["full_dense"]!=row["oracle"]):
            raise ArithmeticError("There are no old classes at T1: matched oracle and Full should coincide")
        old_groups=[xy for group in groups[:-1] for xy in group]
        if old_groups:
            zx,zy=(torch.cat(xs) for xs in zip(*old_groups,strict=True))
            old_scatter=dense_stats(zx,zy,(t-1)*cpt)["scatter"]
        else:
            old_scatter=None
        for adapter in p.model.adapters.values():
            adapter.merge()
        cache=dict(task=t,groups=groups,older=older,test=(z,y),packets=packets,truth=truth,old_scatter=old_scatter)
        save(out,out/f"cache{t:02d}.pt",cache)
        stages.append(dict(task=t,c0=checks,c1=True,readouts=row))
        print(t,display_accuracy(row),flush=True)
    rows=[s["readouts"] for s in stages]
    means={m:score_aia(rows,m) for m in rows[0]}
    write(out,out/"V0.json",dict(status="completed",seed=p.cfg["seed"],mode=job["mode"],tasks=tasks,
          stages=stages,aia=means,zero_optimizer_updates=True,
          rank64_gap_pp=means["oracle_rank64"]-means["full"],
          dense_gap_pp=means["oracle"]-means["full_dense"]))


def display_accuracy(row):
    return {mode:round(100*r["hits"]/r["samples"],4) for mode,r in row.items()}


def apply_map(old, transform, offset):
    return dict(counts=old["counts"],means=old["means"]@transform.T+offset,
                scatter=transform@old["scatter"]@transform.T)


def errors(mode,old,pred,truth,scatter,p):
    n=len(old["means"])
    mu=truth["means"][:n]
    delta=pred["means"]-mu
    before=old["means"]-mu

    def ratio(num,den):
        return float(num/den) if den>0 else None

    def mahal(d):
        return ((d@p*d).sum(1).clamp_min(0)).sqrt()

    old_errors=[]
    for i,(d0,d,md0,md) in enumerate(zip(before.norm(dim=1),delta.norm(dim=1),mahal(before),mahal(delta),strict=True)):
        old_errors.append(dict(mode=mode,kind="mean",class_id=i,euclidean=ratio(d,d0),mahalanobis=ratio(md,md0)))
    diff=pred["scatter"]-scatter
    ref=old["scatter"]-scatter
    chol=torch.linalg.cholesky(p)
    old_errors.append(dict(mode=mode,kind="pooled_scatter",class_id=None,euclidean=ratio(diff.norm(),ref.norm()),
                           mahalanobis=ratio((chol.T@diff@chol).norm(),(chol.T@ref@chol).norm())))
    return old_errors


@torch.inference_mode()
def weighted():
    setup()
    root=Path(os.environ["COHORT_ROOT"])
    out=Path(os.environ["RUN_DIR"])
    job=read(out/"job.json")
    v0=Path(job["v0"])
    reference=read(v0/"V0.json")
    p=build(read(root/"clock.json"))
    cpt=p.cfg["cpt"]
    pbits=p.R
    d,q=pbits.shape
    bands=(math.inf,float(d),d/4,d/16,d/64)
    tags={h:("full" if math.isinf(h) else f"h2={h:g}") for h in bands}
    states={m:None for m in (*tags.values(),"OAT")}
    rows=[]
    for t in range(1,job["tasks"]+1):
        p.budget()
        data=torch.load(v0/f"cache{t:02d}.pt",map_location="cpu",weights_only=True,mmap=True)
        z,y=data["test"]
        packets=data["packets"]
        current=data["groups"][-1]
        stats, bandwidth, errors_out={},{},[]
        truth=data["truth"]
        precision=lda(truth["means"],truth["scatter"],truth["counts"].sum())[0] if t>1 else None
        for mode,old in states.items():
            if mode=="full" or t==1:
                current_stats,w,b,_,mapping=merge(packets,old,pbits,mode="full",return_map=True)
                if old is not None:
                    errors_out+=errors(mode,old,apply_map(old,*mapping),truth,data["old_scatter"],precision)
            else:
                model=lda(old["means"],old["scatter"],old["counts"].sum())
                inputs=bands if mode=="OAT" else (next(h for h in bands if tags[h]==mode),)
                weighted_local=[]
                for (x,y0),(x1,y1) in zip(data["older"],current,strict=True):
                    if not torch.equal(y0,y1):
                        raise ValueError("Current feature alignment differs")
                    weighted_local.append(local_sums(x,x1,pbits,model,inputs))
                fits=fit_grid(weighted_local,pbits)
                h=select_bandwidth(fits,q) if mode=="OAT" else inputs[0]
                if mode=="OAT":
                    bandwidth={tags[k]:dict(ess=v[2],fraction=v[2]/sum(len(a) for a,_ in current),selected=h==k)
                               for k,v in fits.items()}
                if math.isinf(h):
                    current_stats,w,b,_,mapping=merge(packets,old,pbits,mode="full",return_map=True)
                    mapped=apply_map(old,*mapping)
                else:
                    mapped=apply_map(old,*fits[h][:2])
                    current_stats,w,b,_=merge(packets,mapped,pbits,mode="identity")
                errors_out+=errors(mode,old,mapped,truth,data["old_scatter"],precision)
            states[mode]=current_stats
            stats[mode]=scores(z,y,(w,b),cpt)
        if stats["full"]!=reference["stages"][t-1]["readouts"]["full"]:
            raise ArithmeticError("V1 rank-64 full control differs from C0/V0")
        rows.append(dict(task=t,readouts=stats,bandwidth=bandwidth,errors=errors_out))
        print(t,display_accuracy(stats),flush=True)
    aia={mode:score_aia([r["readouts"] for r in rows],mode) for mode in states}
    write(out,out/"V1.json",dict(status="completed",seed=p.cfg["seed"],mode=job["mode"],tasks=job["tasks"],
          stages=rows,aia=aia,delta_aia_pp=aia["OAT"]-aia["full"]))
