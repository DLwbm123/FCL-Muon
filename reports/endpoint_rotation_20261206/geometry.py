"""Recreate the archived RRS Grams and project them into the actual task basis."""
import os
import time
from pathlib import Path
import torch
from fcl.adapter_factors import install_factors
from fcl.math import rrs
from research.route_compare_20261102.pilot import split_support_query
from research.rrs_compression.codec import encode, decode
from research.stat_ablation.runtime import setup, build
from research.transfer_validation.frozen_stage import restore_model


def pilot():
    setup()
    return build({"deadline": float(os.environ["DEADLINE"])})


def location():
    return Path(os.environ["STUDY_ROOT"]) / "src/runs/rrs_shared"


def factor(stage):
    return torch.load(location()/f"factors_{stage:02d}.pt", map_location="cpu", weights_only=True)


def collect(p, stage):
    groups = split_support_query(p.manifest, stage-1, p.cfg["clients"], p.cfg["cpt"], p.cfg["route"]["split_seed"])[0]
    adapters = p.model.adapters
    cfg = p.cfg["rrs_compression"]
    sums = {i:torch.zeros(768,768,dtype=torch.double) for i in adapters}
    for ids in groups:
        if not ids:
            continue
        for a in adapters.values():
            a.collect, a.tokens = True, 0
            a.stat = torch.zeros_like(sums["0"], device=p.device)
        for x, _ in p.loader(p.raw[0],ids,p.cfg["batch"]):
            p.budget()
            p.model.backbone.forward_features(p.test_tf(x.to(p.device)))
        for i,a in adapters.items():
            assert a.tokens == 196*len(ids)
            sums[i] += decode(encode(a.stat.cpu(),rank=cfg["rank"],mode=cfg["mode"]))[0]
            a.collect, a.stat = False, None
    return sums


@torch.no_grad()
def main():
    p = pilot()
    state = restore_model(p,location()/"T1.pt")
    history = state["history"].raw
    del state
    for stage in range(2,11):
        f = factor(stage)
        cur = collect(p,stage)
        metrics = {}
        for i,(a,_,_) in f["layers"].items():
            if stage in (3,5,10):
                expected = rrs(cur[i],history[i],32)[0].double()
                a = a.double()
                gap = float((expected - (expected@a.T)@a).norm()/32**.5)
                assert gap < 1e-5, (stage,i,gap)
                metrics[i] = (a@history[i]@a.T,a@cur[i]@a.T,gap)
            history[i] = history[i]+cur[i]
        if metrics:
            torch.save(metrics, f"metric{stage}.pt")
        install_factors(p.model, f, stage)
        for adapter in p.model.adapters.values():
            adapter.merge()
        print("Recovered",stage,flush=True)


if __name__=="__main__":
    main()
