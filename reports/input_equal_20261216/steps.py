"""Exact equal singular values, with optional input-weighted polar rotation."""
import math
import torch
from research.adamw_combined.pilot import AdamAdapter
from reports.adamw_equal_spectrum_20261207.run import EqualStep, flatten_step, weight_norm

ARMS = ('E','W','P','X')


def inner(a, b):
    return (a*b).sum((-2,-1))


def rotate(d, flat, target, ranks, gram, inputs):
    """D=QH, polar(D C)=Q polar(H C). Use only a small square SVD.
    flat is a positive scalar times Q on full-rank blocks. Its scalar
    cancels in polar(flat.T @ D @ C). Preserve the original truncated step.
    """
    core = flat.mT @ d
    u, s, vh = torch.linalg.svd((core @ inputs).flatten(0,1),full_matrices=False)
    r = d.size(-1)
    ok = s[:, -1] > torch.finfo(d.dtype).eps*max(d.shape[-2:])*s[:, 0]
    ok = ok.view(inputs.shape[:2]) & (ranks == r)
    rotation = (u @ vh).reshape(inputs.shape)
    proposed = flat @ rotation
    length = inner(proposed @ gram, proposed).clamp_min(0).sqrt()
    scaled = proposed*(target/length.clamp_min(1.e-300))[...,None,None]
    return torch.where(ok[...,None,None],scaled,flat), ok


@torch.no_grad()
def numerical_check():
    # Noncommuting, isotropic, deficient, zero. Compare to the tall SVD.
    gen = torch.Generator(device='cuda').manual_seed(9471)
    d = torch.randn(4,768,32,device='cuda',dtype=torch.float64,generator=gen)
    d[2,:,0] = 0
    d[3] = 0
    gram = torch.eye(32,dtype=d.dtype,device=d.device).expand(4,-1,-1)
    m = torch.randn(4,32,32,device=d.device,dtype=d.dtype,generator=gen)
    c = m.mT @ m + gram
    c[1] = gram[1]
    flat, target, n = flatten_step(d,gram)
    alt, ok = rotate(d,flat,target,n,gram,c.unsqueeze(0))
    assert ok[0].tolist() == [True,True,False,False]
    assert torch.equal(alt[0,2:],flat[2:])
    assert torch.allclose(alt[0,1],flat[1],rtol=1e-8,atol=1e-9)
    u, _, vh = torch.linalg.svd((d @ c)[:2],full_matrices=False)
    ref = (u @ vh)*(target[:2]/math.sqrt(32))[:,None,None]
    err = float((ref-alt[0,:2]).abs().max())
    assert err < 1e-8
    loss = lambda e: inner((e-d) @ c,e-d)
    assert loss(alt[0])[0] < loss(flat)[0]
    return err


class InputStep(EqualStep):
    def __init__(self,params,p):
        super().__init__(params,p)
        self.k = p.s['next_client']
        self.mode = p.mode
        self.shadow = self.mode == 'E'
        self.labels = ARMS if self.shadow else (self.mode,)
        self.inputs = torch.stack([p.metrics[m][self.k] for m in self.labels if m!='E'])
        self.fit = p.metrics['W'][self.k]
        self.hold = p.validation[self.k] if self.shadow else None
        self.steps = []
        p.logs.append((self.k, self.labels, self.steps))

    @torch.no_grad()
    def step(self,lr):
        before = torch.stack(self.params).double()
        AdamAdapter.step(self,lr)
        d = torch.stack(self.params).double()-before
        flat,target,ranks = flatten_step(d,self.gram)
        alt, ok = rotate(d,flat,target,ranks,self.gram,self.inputs)
        if self.shadow:
            alt = torch.cat([flat[None],alt])
            ok = torch.cat([(ranks==d.size(-1))[None],ok])
        after = (before+alt).float()
        delta = after.double()-before
        actual = inner(delta @ self.gram,delta).clamp_min(0).sqrt()
        error = (actual-target).abs()
        tol = 2e-6*target + 4*torch.finfo(torch.float32).eps*(before.norm(dim=(1,2))+target)
        if not (error<=tol).all() or not torch.isfinite(after).all():
            raise ArithmeticError('actual write norm or finiteness')
        # Only row zero is ever written. On E, rows 1: are measurement-only.
        torch._foreach_copy_(self.params,list(after[0].unbind()))
        pos, full = ranks>0, ranks==d.size(-1)
        r = d.size(-1)
        I = torch.eye(r,dtype=d.dtype,device=d.device)
        dd = delta.mT @ delta
        avg = dd.diagonal(dim1=-2,dim2=-1).mean(-1)
        defect = ((dd/avg.clamp_min(1e-300)[...,None,None]-I).norm(dim=(-1,-2))/math.sqrt(r))
        defect = torch.where(full,defect,0.)
        residual = delta-d
        residual_gram = residual.mT @ residual
        fit_loss = inner(residual_gram,self.fit)
        # Frobenius angle in actual weight space, relative to E on this proposal.
        base = (before+flat).float().double()-before
        cosine = inner(delta @ self.gram,base)/(actual*weight_norm(base,self.gram)).clamp_min(1.e-300)
        angle = torch.where(pos,torch.rad2deg(cosine.clamp(-1,1).acos()),0.)
        if self.shadow:
            angle[0].zero_()
        values = [target.expand_as(error), actual, error, defect, pos.expand_as(ok),
                  full.expand_as(ok), (full & ~ok), angle, fit_loss]
        if self.shadow:
            hold_loss = inner(residual_gram,self.hold)
            hold_signal = inner(d.mT @ d,self.hold)
            values.extend([hold_loss,hold_signal.expand_as(hold_loss)])
        batch = torch.stack(values,dim=-1)
        if not torch.isfinite(batch).all():
            raise FloatingPointError('invalid diagnostic')
        self.steps.append(batch)


def measurements(p,records):
    rows, blocks = [], []
    assert len(p.logs)==len(records)==10
    for (k,labels,steps),rec in zip(p.logs,records,strict=True):
        assert k==rec['client'] and len(steps)==rec['steps']
        x = torch.stack(steps).cpu()
        for i,label in enumerate(labels):
            data = x[:,i]
            def reduce(z):
                v = z.sum((0,1)).tolist()
                row = dict(matrices=z.shape[0]*z.shape[1],nonzero=int(v[4]),
                           full_rank=int(v[5]),product_fallback=int(v[6]),
                           step_target_sum=v[0],step_actual_sum=v[1],
                           max_norm_error=float(z[:,:,2].max()),max_gram_defect=float(z[:,:,3].max()),
                           angle_sum_deg=v[7],fit_loss=v[8])
                if len(v)>9:
                    row.update(val_loss=v[9],val_proposal_energy=v[10])
                return row
            rows.append(dict(slot=k,arm=label,steps=len(steps),visits=rec['visited'],
                             train_loss=rec['loss'],**reduce(data)))
            if p.mode=='E':
                for b in range(24):
                    blocks.append(dict(slot=k,arm=label,layer=b//2,block='QV'[b%2],
                                       **reduce(data[:,b:b+1])))
    return rows,blocks
