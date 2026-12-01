"""Task-boundary archives for the single Q/V LoRA basis and its two factors."""

import torch

from .checkpoint import atomic_save


def capture(model):
    return {idx: tuple(t.detach().cpu().clone() for t in (a.A,a.Bq,a.Bv))
            for idx,a in model.adapters.items()}


def save_factors(out, task, model):
    if any(a.merged for a in model.adapters.values()):
        raise ValueError("Archive the active task before merging the adapter")
    path = out/f"factors_{task+1:02d}.pt"
    factors = capture(model)
    if path.exists():
        old = torch.load(path,map_location="cpu",weights_only=True)
        if old["task"] != task+1 or old["layers"].keys()!=factors.keys() or any(
                not torch.equal(x,y) for i,layers in factors.items() for x,y in zip(layers,old["layers"][i],strict=True)):
            raise ValueError("Task factor archive differs from the resumed state")
        return
    atomic_save({"task":task+1,"layers":factors},path)


@torch.no_grad()
def install_factors(model, archive, task):
    if archive["task"]!=task or archive["layers"].keys()!=model.adapters.keys():
        raise ValueError("Factor archive and task/model differ")
    for i,adapter in model.adapters.items():
        a,bq,bv = archive["layers"][i]
        if (a.shape!=adapter.A.shape or bq.shape!=adapter.Bq.shape or bv.shape!=adapter.Bv.shape
                or any(t.dtype!=torch.float32 for t in (a,bq,bv,adapter.base.weight))):
            raise ValueError("Incompatible or non-FP32 archived factor")
        adapter.start(a)
        adapter.Bq.copy_(bq)
        adapter.Bv.copy_(bv)
