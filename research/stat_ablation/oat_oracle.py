"""Extract frozen normalized ViT features and score the two diagnostic oracles."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F

from research.adamw_t10.storage import write
from research.stat_ablation.oat import lda
from research.stat_ablation.runtime import build, setup, validate
from research.stat_ablation.statistics import dense_scatter, local_packet, merge
from research.transfer_validation.frozen_stage import restore_model


def features(pilot, split, ids):
    blocks = []
    for x,y in pilot.loader(pilot.raw[split],ids,pilot.cfg["batch"]):
        pilot.budget()
        z = pilot.model.backbone.forward_features(pilot.test_tf(x.to(pilot.device)))[:,0]
        blocks.append((F.normalize(z,dim=1).cpu(),y.cpu()))
    return tuple(torch.cat(v) for v in zip(*blocks,strict=True))


def train_features(pilot, task):
    return [features(pilot,0,ids) for ids in pilot.manifest["partitions"]["train"][task-1] if ids]


def test_features(pilot, task):
    return tuple(torch.cat(v) for v in zip(*(features(pilot,1,pilot.ids("test",i))
                                               for i in range(task)),strict=True))


def test_matrix(z,y,w,b):
    w,b = w.float().cuda(),b.float().cuda()
    predicted = F.linear(z.cuda(),w,b).argmax(1).cpu()
    n=len(w)
    return torch.bincount(y*n+predicted,minlength=n*n).reshape(n,n)


def accuracy(cm,cpt):
    n = len(cm)-cpt
    total = cm.sum(1)
    hit = cm.diag()
    return dict(samples=int(total.sum()),hits=int(hit.sum()),old_n=int(total[:n].sum()),
                old_hits=int(hit[:n].sum()),new_n=int(total[n:].sum()),new_hits=int(hit[n:].sum()))


def dense_stats(z,y,classes):
    z=z.double()
    counts=torch.bincount(y,minlength=classes).double()
    if len(counts)!=classes or bool((counts<=0).any()):
        raise ValueError("Missing a class in the oracle")
    means=torch.zeros(classes,z.shape[1],dtype=z.dtype)
    means.index_add_(0,y,z)
    means/=counts[:,None]
    residual=z-means[y]
    return dict(counts=counts,means=means,scatter=residual.T@residual)


def dense_packets(packets, items, offset, cpt):
    return [dict(packet,scatter=dense_scatter(z,y-offset,cpt))
            for packet,(z,y) in zip(packets,items,strict=True)]


def oracle(pilot, groups, *, matched_dense=False):
    cpt=pilot.cfg["cpt"]
    packed,dense_groups=[],[]
    for i,items in enumerate(groups):
        batch=[local_packet(z,z,y-i*cpt,cpt,pilot.R,pilot.cfg["head_rank"])[0] for z,y in items]
        packed.append(merge(batch,None,pilot.R,mode="identity")[0])
        if matched_dense:
            dense_groups.append(merge(dense_packets(batch,items,i*cpt,cpt),None,pilot.R,mode="identity")[0])
    compressed = dict(counts=torch.cat([p["counts"] for p in packed]),
                      means=torch.cat([p["means"] for p in packed]),scatter=sum(p["scatter"] for p in packed))
    z,y = (torch.cat(v) for v in zip(*(pair for group in groups for pair in group),strict=True))
    dense = dense_stats(z,y,len(groups)*cpt)
    if matched_dense and any(not torch.equal(x[key],y[key])
                             for x,y in zip(packed,dense_groups,strict=True) for key in ("counts","means")):
        raise ArithmeticError("Codec control changed counts or class means")
    oracle_dense = dict(compressed,scatter=sum(p["scatter"] for p in dense_groups)) if matched_dense else dense
    heads = {}
    for name,state in (("oracle",oracle_dense),("oracle_rank64",compressed)):
        _,w,b = lda(state["means"],state["scatter"],state["counts"].sum())
        heads[name]=(w,b)
    return dense,compressed,heads


def collect_full(z,y,head,description,cpt,max_hits=1):
    cm=test_matrix(z,y,*head)
    expected=torch.tensor(description["confusion"])
    hit_delta=int(cm.diag().sum()-expected.diag().sum())
    if not torch.equal(cm.sum(1),expected.sum(1)) or abs(hit_delta)>max_hits:
        raise ArithmeticError(f"C0: count differs by {hit_delta} or class test coverage changed")
    return dict(hit_delta=hit_delta,confusion_l1=int((cm-expected).abs().sum()),
                accuracy=accuracy(cm,cpt))


@torch.inference_mode()
def preview():
    setup()
    source,template=validate()
    root=Path(os.environ["COHORT_ROOT"])
    out=Path(os.environ["RUN_DIR"])
    import json
    job=json.loads((out/"job.json").read_text())
    clock=json.loads((root/"clock.json").read_text())
    p=build(clock)
    state=restore_model(p,Path(job["source"])/"src/runs/rrs_shared/T5.pt")
    if state["task"]!=5 or state["merges"]!=list(range(5)):
        raise ValueError("Expected the committed T5 encoder")
    z,y=test_features(p,5)
    cpt=p.cfg["cpt"]
    report=state["stages"][4]["branch_readouts"]["full"]
    expected=job["archived_full"]
    if abs(report["all_seen"]-expected)>1e-12:
        raise ValueError("Checkpoint Full readout differs from published T5 CSV")
    check=collect_full(z,y,state["branch_heads"]["full"],report,cpt)
    if Path(os.environ["STUDY_ROOT"])!=out:
        raise ValueError("Preview must write to its own registered directory")
    groups=[train_features(p,task) for task in range(1,6)]
    _,_,readouts=oracle(p,groups)
    outdata={name:accuracy(test_matrix(z,y,*head),cpt) for name,head in readouts.items()}
    write(out,out/"PREVIEW.json",dict(status="completed",task=5,source_mode=job["mode"],
          archived_full=expected,full_checkpoint_check=check,optimizer_updates=0,readouts=outdata))
    print(json.dumps(outdata),flush=True)
