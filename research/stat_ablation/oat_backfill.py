"""Verify reconstructed encoders and new training reports against the frozen archive."""

import json
import os
from pathlib import Path
import torch

from fcl.adapter_factors import install_factors
from research.adamw_t10.storage import write
from research.stat_ablation.runtime import build,setup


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
    receipt=read(run/("COMPLETE.json" if horizon==10 else "PREFIX.json"))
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
        for mode,ref in archive["stages"][t-1]["branch_readouts"].items():
            actual=measured["stages"][-1]["branch_readouts"][mode]
            if actual["all_seen"]!=ref["all_seen"]:
                raise ArithmeticError(f"The archived accuracy differs at T{t}, {mode}")
            checks.append(dict(task=t,mode=mode,samples=sum(map(sum,ref["confusion"])),
                 accuracy=actual["all_seen"],raw_confusion_equal=actual["confusion"]==ref["confusion"],
                 centered_confusion_equal=actual["centered"]["confusion"]==ref["centered"]["confusion"]))
    write(out,out/"AUDIT.json",dict(status="completed",mode=job["mode"],tasks=horizon,anchors=anchors,
          stages=checks,saved_factor_bytes=sum(x.stat().st_size for x in (train/"src/runs/rrs_shared").glob("factors_*.pt"))))
    print(json.dumps({"anchors":{a["stage"]:a["max_abs"] for a in anchors},"checks":len(checks)}),flush=True)
