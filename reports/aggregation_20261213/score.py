"""One fixed classifier. Compare sample transitions in memory, export counts only."""
import numpy as np
import torch
from torch.nn import functional as F

from predict import rival
from research.stat_ablation.oat_oracle import features


@torch.no_grad()
def install(p, matrices):
    for b,x in zip(p.model.b_parameters(),matrices,strict=True):
        assert x.dtype in (np.float64,np.float32) and x.shape==tuple(b.shape)
        b.copy_(torch.from_numpy(x).float())


@torch.no_grad()
def validation(p, group, head, capture=False):
    # This is the common task-start input, with zero current B. No top-rank
    # compression, labels or endpoint-specific inputs enter this measurement.
    if capture:
        assert all(not b.count_nonzero() for b in p.model.b_parameters())
        for a in p.model.adapters.values():
            a.collect=True
            a.tokens=0
            a.stat=torch.zeros(768,768,dtype=torch.double,device=p.device)
    moments = []
    try:
        z,y = features(p,0,group)
        if capture:
            for a in p.model.adapters.values():
                assert a.tokens==len(group)*p.model.backbone.patch_embed.num_patches
                basis = a.A.double()
                projected = basis@a.stat@basis.T/a.tokens
                moments.append(((projected+projected.T)*.5).cpu().numpy())
    finally:
        if capture:
            for a in p.model.adapters.values():
                a.collect=False
                a.stat=None
    _,w,b = head
    cut = len(w)-20
    y = y.to(p.device)
    assert y.min()>=cut and y.max()<len(w) and len(y)==len(group)
    s = F.linear(z.to(p.device).double(),w,b)
    pred = s.argmax(1)
    loss = rival(s,y,cut)
    in_loss = F.cross_entropy(s[:,cut:],y-cut,reduction='none')
    win = pred==y
    local = s[:,cut:].argmax(1)+cut==y
    old = pred<cut
    lost = local & ~win
    assert torch.isfinite(loss).all() and torch.isfinite(in_loss).all()
    assert (win<=local).all() and (lost<=old).all()
    return (dict(loss=float(loss.mean()),within_ce=float(in_loss.mean()),
                 hits=int(win.sum()),within=int(local.sum()),new_to_old=int(old.sum()),
                 stolen=int(lost.sum())),
            dict(hit=win.cpu().numpy(),inside=local.cpu().numpy(),old=old.cpu().numpy(),
                 y=y.cpu().numpy(),pred=pred.cpu().numpy()),moments)


def transitions(start,local,fed,arm):
    assert all(np.array_equal(start['y'],x['y']) for x in (local,fed,arm))
    s,l,f,h = [x['hit'] for x in (start,local,fed,arm)]
    learned = ~s & l
    missing = learned & ~f
    lost = l & ~f
    data = dict(learned=learned,learn_lost=learned & ~h,learn_lost_old=learned & arm['old'],
                learn_kept=learned & h,learn_extra_lost=learned & f & ~h,
                learn_rescued=missing & h, learn_rescued_old=missing & h & fed['old'],
                local_lost=l & ~h, local_lost_old=l & arm['old'],
                local_lost_inside=l & ~arm['inside'],local_recovered=~l & h,
                fed_rescued=~f & h, fed_rescued_old=fed['old'] & h,
                fed_new_loss=f & ~h, fed_new_loss_old=f & arm['old'],
                fed_rescued_local=lost & h, fed_changed=arm['pred']!=fed['pred'],
                local_lost_stolen=l & arm['inside'] & arm['old'],
                start_gain=~s & h, start_loss=s & ~h)
    return {k:int(v.sum()) for k,v in data.items()}
