"""Verify reconstructed encoders and new training reports against the frozen archive."""

import json
import os
from pathlib import Path
import torch
import torch.nn.functional as F

from fcl.adapter_factors import install_factors
from research.adamw_t10.storage import write
from research.stat_ablation.runtime import build,setup
from research.adamw_t10.pilot import centered_logits
from research.stat_ablation.oat_oracle import test_features


def read(path):
    return json.loads(path.read_text())


def maximum_delta(model,path):
    snapshot=torch.load(path,map_location="cpu",mmap=True,weights_only=False)
    expected={key.removeprefix("backbone."):v for key,v in snapshot["model"].items() if key.startswith("backbone.")}
    live=model.backbone.state_dict()
    if expected.keys()!=live.keys():
        raise ValueError("Encoder tensor identities differ")
    errors={}
    for key,value in live.items():
        value=value.detach().cpu()
        reference=expected[key]
        if (value.shape,value.dtype)!=(reference.shape,reference.dtype):
            raise ValueError("Encoder tensor size or precision differs")
        errors[key]=float((value.double()-reference.double()).abs().max()) if value.numel() else 0.
    return dict(stage=snapshot["state"]["task"],tensors=len(errors),max_abs=max(errors.values()),
                different_tensors={key:value for key,value in errors.items() if value},
                tensor_max_abs=errors)


@torch.inference_mode()
def audit():
    setup()
    root=Path(os.environ["COHORT_ROOT"])
    out=Path(os.environ["RUN_DIR"])
    job=read(out/"job.json")
    p=build(read(root/"clock.json"))
    train=root/job["train_lane"]
    source=Path(job["source"])
    horizon=job["tasks"]
    archive=read(source/f"src/reports/rrs_shared/T{horizon}.json")
    run=train/"src/reports/rrs_shared"
    terminal=run/("COMPLETE.json" if horizon==10 else "PREFIX.json")
    known_exception=(not terminal.exists() and job.get("allow_seed1_terminal_exception",False)
                     and p.cfg["seed"]==1 and horizon==10)
    if not known_exception:
        receipt=read(terminal)
        if receipt["status"]!="completed" or receipt["tasks"]!=horizon:
            raise ValueError("Backfill did not finish with a complete receipt")
    checks,anchors=[],[]
    for t in range(1,horizon+1):
        path=train/"src/runs/rrs_shared"/f"factors_{t:02d}.pt"
        install_factors(p.model,torch.load(path,map_location="cpu",weights_only=True),t)
        for adapter in p.model.adapters.values():
            adapter.merge()
        if t in (1,5):
            check=maximum_delta(p.model,source/"src/runs/rrs_shared"/f"T{t}.pt")
            if check["stage"]!=t or check["max_abs"]!=0:
                raise ArithmeticError(f"FP32 reconstruction failed T{t}: {check['max_abs']}")
            anchors.append(check)
        measured=read(run/f"T{t}.json")
        if measured["status"]!="evaluated_and_reload_verified" or measured["task"]!=t:
            raise ValueError("Unverified stage receipt")
        for mode,ref in archive["stages"][t-1]["branch_readouts"].items():
            actual=measured["stages"][-1]["branch_readouts"][mode]
            if actual["all_seen"]!=ref["all_seen"]:
                raise ArithmeticError(f"The archived accuracy differs at T{t}, {mode}")
            checks.append(dict(task=t,mode=mode,samples=sum(map(sum,ref["confusion"])),
                 accuracy=actual["all_seen"],raw_confusion_equal=actual["confusion"]==ref["confusion"],
                 centered_confusion_equal=actual["centered"]["confusion"]==ref["centered"]["confusion"]))
    exception=None
    if known_exception:
        latest=torch.load(train/"src/runs/rrs_shared/latest.pt",map_location="cpu",mmap=True,weights_only=False)
        state=latest["state"]
        if state["phase"]!="complete" or state["merges"]!=list(range(10)) or not all(latest["merged_flags"].values()):
            raise ValueError("Seed 1 lacks a committed terminal encoder")
        if any(not (c["raw_confusion_equal"] and c["centered_confusion_equal"]) for c in checks):
            raise ValueError("Seed 1 unmerged official readouts differ from the reference")
        for key in ("client_rounds","training_visits","training_steps"):
            if measured[key]!=archive[key]:
                raise ValueError("Seed 1 training coverage differs from the archive")
        z,y=test_features(p,horizon)
        cpt=p.cfg["cpt"]
        exception={}
        for mode,(w,b) in state["branch_heads"].items():
            logits=F.linear(z.cuda(),w.float().cuda(),b.float().cuda()).cpu()
            split=archive["stages"][-1]["branch_readouts"][mode]
            for kind,result in (("raw",logits),("centered",centered_logits(logits,cpt))):
                cm=torch.bincount(y*len(w)+result.argmax(1),minlength=len(w)**2).reshape(len(w),len(w))
                expected=torch.tensor((split if kind=="raw" else split["centered"])["confusion"])
                change=cm-expected
                allowed=2 if (mode,kind)==("translation","raw") else 0
                if not torch.equal(cm.diag(),expected.diag()) or not torch.equal(cm.sum(1),expected.sum(1)) or int(change.abs().sum())>allowed:
                    raise ValueError("Seed 1 postmerge mismatch exceeds the known exception")
                exception[mode+"_"+kind]=int(change.abs().sum())
    write(out,out/"AUDIT.json",dict(status="completed",mode=job["mode"],tasks=horizon,anchors=anchors,
          stages=checks,known_seed1_merge_exception=exception,saved_factor_bytes=sum(x.stat().st_size for x in (train/"src/runs/rrs_shared").glob("factors_*.pt"))))
    print(json.dumps({"anchors":{a["stage"]:a["max_abs"] for a in anchors},"checks":len(checks)}),flush=True)
