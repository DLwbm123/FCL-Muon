"""Wide virtual proposals use only the current support. No query features enter."""
import numpy as np
import torch

from fcl.checkpoint import rng_state
from research.adamw_combined.pilot import AdamAdapter
from research.aggregation_utility.pilot import passive_probe,zero_probe
from limits import guard
from solver import select,signed_qr,sym


def basis(p):
    return torch.stack([a.A.detach().cpu() for a in p.model.adapters.values()])


@torch.no_grad()
def coordinates(p):
    outputs = {}
    for name,adapter in p.model.adapters.items():
        s = p.s['pending'][name].double().cuda()
        h = p.s['history'].raw[name].double().cuda()
        jitter = p.jitters[name]
        l = torch.linalg.cholesky((h+h.T)/2+jitter*torch.eye(len(s),device=s.device,dtype=s.dtype))
        y = torch.linalg.solve_triangular(l,s,upper=False)
        whitened = torch.linalg.solve_triangular(l,y.T,upper=False).T
        vals,vec = torch.linalg.eigh((whitened+whitened.T)/2)
        lam = vals[-64:].flip(0).cpu().numpy()
        z = torch.linalg.solve_triangular(l.T,vec[:,-64:].flip(1),upper=True).cpu().numpy()
        a = adapter.A.double().cpu().numpy()
        cols,_ = signed_qr(z[:,:32])
        dist = float(np.linalg.norm(cols-a.T @ (a @ cols)))
        assert dist<1.e-5 and len(lam)==64
        u,_ = signed_qr(np.column_stack((a.T,z[:,32:])))
        assert np.linalg.norm(u.T@u-np.eye(64))<1.e-10
        outputs[name] = (a,u,z,lam,dist)
    return outputs


def proposals(p,s,frames):
    """Isolated zero-state step on sample-mean gradients, not a training epoch."""
    before = rng_state()
    head = p.model.rows[-1].detach().clone()
    temp = {n:torch.tensor(row[1],device=p.device,dtype=torch.float32) for n,row in frames.items()}
    refs = []
    with passive_probe(p.model):
        for group in s:
            guard()
            with zero_probe(p.model,temp) as blocks:
                variables = [x for pair in blocks.values() for x in pair]
                assert len(variables)==24
                acc = torch.zeros(24,768,64,dtype=torch.double,device=p.device)
                seen = 0
                for x,y in p.loader(p.raw[0],group,p.cfg['batch']):
                    p.budget()
                    for v in variables:
                        v.grad = None
                    p.backward_loss(p.test_tf(x.to(p.device)),y.to(p.device))
                    acc.add_(torch.stack([v.grad for v in variables]).double(),alpha=len(y))
                    seen += len(y)
                assert seen==len(group)
                opt = AdamAdapter(variables)
                for v,g in zip(variables,(acc/seen).float().unbind(),strict=True):
                    v.grad = g
                opt.step(p.cfg['lr'])
                result = torch.stack([v.detach() for v in variables])
                assert torch.isfinite(result).all()
                refs.append(result.cpu())
    after = rng_state()
    assert torch.equal(before['torch'],after['torch'])
    assert torch.equal(before['cuda'][0],after['cuda'][0])
    assert torch.equal(head,p.model.rows[-1])
    assert not any(b.count_nonzero() for b in p.model.b_parameters())
    return torch.stack(refs).reshape(10,12,2,768,64)


def choose(p,s,seed,t):
    frames = coordinates(p)
    matrices = proposals(p,s,frames)
    sizes = torch.tensor(p.tokens,dtype=torch.float64)
    weights = (sizes/sizes.sum()).numpy()
    results = {k:[] for k in 'JKG'}
    rows = []
    for layer,(name,entry) in enumerate(frames.items()):
        guard()
        a,u,z,lam,dist = entry
        raw = torch.stack(p.packets[name])
        assert torch.allclose(raw.sum(0),p.s['pending'][name],atol=1.e-9,rtol=1.e-10)
        ux = torch.from_numpy(u)
        c = sym(((ux.T @ raw @ ux)/sizes[:,None,None]).numpy())
        b,info = select(a,u,z,lam,p.s['pending'][name].numpy(),
                        p.s['history'].raw[name].numpy(),p.jitters[name],
                        c,matrices[:,layer].double().numpy(),weights,
                        202612160+100*seed+t+1000*(layer+1))
        for k in results:
            results[k].append(torch.from_numpy(b[k]).float())
        rows.extend([dict(seed=seed,stage=t,layer=layer,base_distance=dist,**r) for r in info])
    dispatch = {k:torch.stack(v) for k,v in results.items()}
    dispatch['R'] = dispatch['J']
    dispatch['D'] = basis(p)
    moments = {}
    # Reproject original decoded statistics using the dispatched FP32 gauge.
    for k in 'JKG':
        per_layer = []
        for i,name in enumerate(frames):
            a = dispatch[k][i].double()
            raw = torch.stack(p.packets[name])
            x = (a @ raw @ a.T)/sizes[:,None,None]
            per_layer.append((x+x.mT)*.5)
        moments[k] = torch.stack(per_layer,dim=1).repeat_interleave(2,1)
    p.packets = {}
    return dispatch,moments,rows
