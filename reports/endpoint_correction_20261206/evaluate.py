"""Independent endpoint interventions on archived B factors."""
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import normalize
from torch.func import functional_call, jvp

from evaluate_previous import readouts, scores, dump
from geometry import pilot, location, factor
from fcl.adapter_factors import install_factors
from research.transfer_validation.frozen_stage import restore_model
from research.stat_ablation.oat_oracle import train_features, test_features
from research.stat_ablation.oat_replay import packed
from reports.transport_width_20261206.replay import fit, choose_weights, nested_basis


def residual_operator(x, y, z, cut, basis, prior):
    """Linear map from all per-image feature shifts to class cross-fit residuals."""
    construction = ((y-cut) % 2 == 0)
    h = x @ basis[:, :64]
    rows, bands = [], []
    for c in range(cut, cut+20):
        held = y == c
        used = construction & ~held
        pairs = [(x[used], z[used]-x[used])]
        weights, band, _ = choose_weights(pairs, prior)
        w = weights[0]
        w = w/w.sum()
        hm = w @ h[used]
        hc = h[used]-hm
        cov = hc.T @ (w[:, None]*hc)
        ridge = .1*cov.trace()/64+1e-6
        slope = torch.linalg.solve(cov+ridge*torch.eye(64,dtype=x.dtype), h[held].mean(0)-hm)
        row = held.double()/held.sum()
        row[used] = -w*(1+hc@slope)
        tr, off = fit(pairs,basis,None if band==float('inf') else weights)[0][64]
        direct = z[held].mean(0) - (x[held].mean(0)@tr.T+off)
        assert (row@(z-x)-direct).abs().max()<2e-6
        rows.append(row)
        bands.append(None if band==float('inf') else band)
    return torch.stack(rows), construction, bands


class Features(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        return normalize(self.backbone.forward_features(x)[:, 0],dim=1)


def directions(p, ids, expected_y, operator, residual, origin):
    net = Features(p.model.backbone)
    params = dict((k,v) for k,v in net.named_parameters() if k.endswith(('.Bq','.Bv')))
    assert len(params)==24 and all(v.requires_grad for v in params.values())
    keys = list(params)
    xs = []
    labels = []
    for x,y in p.loader(p.raw[0],ids,12):
        xs.append(p.test_tf(x.cuda()).detach())
        labels.append(y)
    assert torch.equal(torch.cat(labels),expected_y)
    P = operator.cuda()
    values = tuple(params.values())

    def jac(direction):
        tangents = tuple(direction.view_as(origin)[i].view_as(v) for i,v in enumerate(values))
        outputs = []
        with torch.no_grad():
            for x in xs:
                def apply(*vals):
                    return functional_call(net,dict(zip(keys,vals)),(x,))
                outputs.append(jvp(apply,values,tangents)[1])
        return P@torch.cat(outputs).double()

    def adjoint(u):
        weights = (P.T@u).float()
        total = torch.zeros_like(origin)
        offset = 0
        for x in xs:
            out = net(x)
            grads = torch.autograd.grad(out,values,weights[offset:offset+len(x)])
            total += torch.stack(grads)
            offset += len(x)
        return total

    g = adjoint(residual.cuda())
    jg = jac(g)
    dot = lambda a,b: torch.sum(a.double()*b.double()).item()
    g2 = dot(g,g)
    assert g2>0 and abs(dot(jg,residual.cuda())/g2-1)<.003
    damping = .1*dot(jg,jg)/g2
    e = torch.zeros_like(g)
    res = -g
    v = res.clone()
    rr = g2
    for iteration in range(1,9):
        jv = -jg if iteration==1 else jac(v)
        hv = adjoint(jv)+damping*v
        alpha = rr/dot(v,hv)
        assert alpha>0
        e += alpha*v
        res = res-alpha*hv
        nxt = dot(res,res)
        relative = (nxt/g2)**.5
        print('Solver',iteration,round(relative,5),flush=True)
        if relative < .02:
            break
        v = res+(nxt/rr)*v
        rr = nxt
    size = min(e.norm().item(),.10*origin.norm().item())
    info = dict(damping=damping,iterations=iteration,relative_solver_residual=relative,
                correction_norm=size,relative_step=size/origin.norm().item(),
                gradient_cosine=-dot(e,g)/(e.double().norm().item()*g2**.5))
    return dict(fedavg=torch.zeros_like(e),shrink=-origin*size/origin.norm(),
                gradient=-g*size/g.norm(),spectral=e*size/e.norm()),info


def main():
    cache = Path(os.environ['CACHE'])
    p = pilot()
    seed = p.cfg['seed']
    restore_model(p,location()/'T1.pt')
    basis = nested_basis()
    prev = prev_oat = None
    for t in range(1,11):
        data = torch.load(cache/f'cache{t:02}.pt',mmap=True,weights_only=True)
        hist,hist_oat,_ = readouts(p,t,data,data['packets'],data['groups'][-1],prev,prev_oat,basis)
        if t>1:
            install_factors(p.model,factor(t),t)
        if t in (5,10):
            cut = (t-1)*20
            ids = sum((list(g) for g in p.manifest['partitions']['train'][t-1]),[])
            x,y = (torch.cat(col) for col in zip(*data['older']))
            z,zy = (torch.cat(col) for col in zip(*data['groups'][-1]))
            assert torch.equal(y,zy) and len(ids)==len(y)
            P,mask,bands = residual_operator(x.double(),y,z.double(),cut,basis,prev)
            pars = [v for a in p.model.adapters.values() for v in (a.Bq,a.Bv)]
            for v in pars:
                v.requires_grad_(True)
            origin = torch.stack([v.detach() for v in pars])
            residual = P[::2]@(z.double()-x.double())
            steps,info = directions(p,[i for i,m in zip(ids,mask.tolist()) if m],y[mask],
                                    P[::2,mask],residual,origin)
            result = []
            with torch.no_grad():
                for arm, step in steps.items():
                    for v,new in zip(pars,origin+step):
                        v.copy_(new)
                    current = train_features(p,t)
                    new,yc = (torch.cat(col) for col in zip(*current))
                    assert torch.equal(y,yc)
                    r = P@(new.double()-x.double())
                    if arm=='fedavg':
                        assert (r[::2]-residual).abs().max()<2e-6
                    packets = packed(p,data['older'],current,t)
                    _,_,heads = readouts(p,t,data,packets,current,prev,prev_oat,basis)
                    test,yt = test_features(p,t)
                    assert torch.equal(yt,data['test'][1])
                    w,b,_ = heads['OAT64']
                    row = scores(test,yt,w,b,cut)
                    if arm=='fedavg':
                        ref = json.loads((Path(os.environ['REFERENCE'])/str(seed)/f'endpoint{t}.json').read_text())
                        ref = next(a for a in ref['rows'] if a['arm']==arm and a['readout']=='OAT64')
                        assert all(row[k]==ref[k] for k in ('old_hits','new_hits','old_within_hits','old_n','new_n'))
                    actual = (torch.stack(pars)-origin).norm().item()
                    assert arm=='fedavg' or abs(actual/info['correction_norm']-1)<1e-5
                    result.append(dict(seed=seed,stage=t,arm=arm,step_norm=actual,
                        fit_rms=r[::2].square().sum(1).mean().sqrt().item(),
                        holdout_rms=r[1::2].square().sum(1).mean().sqrt().item(),**row))
                    print('Scored',t,arm,flush=True)
                for v,o in zip(pars,origin):
                    v.copy_(o)
            dump(f'endpoint{t}.json',dict(rows=result,solver=info,bands=bands))
        if t>1:
            for a in p.model.adapters.values():
                a.merge()
        prev,prev_oat=hist,hist_oat
    print('Complete',flush=True)


if __name__=='__main__':
    main()
