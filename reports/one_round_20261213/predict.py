"""One fixed proxy head, two probes, three bases. The selector has no validation input."""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

import choice
from research.aggregation_utility.pilot import passive_probe, zero_probe
from research.stat_ablation.oat import lda
from research.stat_ablation.oat_oracle import features

ARMS = ('rrs', 'average', 'floor')
LR = 2e-4


@torch.no_grad()
def readout(p, fit, state, old):
    cut = len(old)
    assert cut == p.s['task'] * 20 == len(state['counts'])
    sums = torch.zeros(20, 768, dtype=torch.double)
    counts = torch.zeros(20, dtype=torch.long)
    for ids in fit:
        z, y = features(p, 0, ids)
        sums.index_add_(0, y-cut, z.double())
        counts += torch.bincount(y-cut, minlength=20)
    assert min(counts) > 0 and int(counts.sum()) == sum(map(len, fit))
    mu = sums / counts[:, None]
    _, w, b = lda(torch.cat((old, mu)), state['scatter'], state['counts'].sum())
    return F.normalize(mu, dim=1).float().to(p.device), w.to(p.device), b.to(p.device)


def rival(logits, y, cut):
    true = logits.gather(1, y[:, None]).squeeze(1)
    # logaddexp remains stable for large LDA margins in either direction.
    gap = torch.logsumexp(logits[:, :cut], 1) - true
    return torch.logaddexp(gap, torch.zeros_like(gap))


@torch.no_grad()
def evaluate(p, groups, head):
    _, w, b = head
    cut = len(w)-20
    rows = []
    for ids in groups:
        z, y = features(p, 0, ids)
        y = y.to(p.device)
        logits = F.linear(z.to(p.device).double(), w, b)
        loss = rival(logits, y, cut)
        pred = logits.argmax(1)
        assert torch.isfinite(loss).all() and len(y) == len(ids)
        rows.append(dict(loss=float(loss.mean()), hits=int((pred == y).sum()),
                         new_to_old=int((pred < cut).sum()),
                         within=int((logits[:, cut:].argmax(1)+cut == y).sum())))
    return rows


def gradients(p, groups, head, pools, query):
    prototype, w, b = head
    cut = len(w)-20
    mats = {i: torch.as_tensor(a, dtype=torch.float32, device=p.device)
            for i, a in pools.items()}
    if query:
        # The identity columns are a local diagnostic only. No full gradient is retained.
        eye = torch.eye(768, device=p.device)
        mats = {i: torch.cat((a, eye), dim=1) for i, a in mats.items()}
    result = {i: [] for i in pools}
    diagnostics = []
    with passive_probe(p.model), zero_probe(p.model, mats) as probes:
        for ids in groups:
            for pair in probes.values():
                for par in pair:
                    par.grad = None
            loss_sum = 0.
            for x, y in p.loader(p.raw[0], ids, p.cfg['batch']):
                p.budget()
                p.check_labels(y)
                y = y.to(p.device)
                z = F.normalize(p.model.backbone.forward_features(p.test_tf(x.to(p.device)))[:, 0], dim=1)
                if query:
                    loss = rival(F.linear(z.double(), w, b), y, cut).sum()
                else:
                    loss = F.cross_entropy(16*F.linear(z, prototype), y-cut, reduction='sum')
                assert torch.isfinite(loss)
                (loss/len(ids)).backward()
                loss_sum += float(loss.detach())
            projected = total = reference = 0.
            for i, pair in probes.items():
                g = torch.stack([par.grad.detach() for par in pair])
                m = pools[i].shape[1]
                assert torch.isfinite(g).all()
                result[i].append(g[..., :m].contiguous().cpu().numpy())
                if query:
                    projected += float(g[..., :m].double().square().sum())
                    reference += float(g[..., :32].double().square().sum())
                    total += float(g[..., m:].double().square().sum())
            if query:
                assert 0 <= reference <= projected <= total*(1+1e-5)
                diagnostics.append(dict(query_loss=loss_sum/len(ids),
                                        query_norm=total**.5, energy_pool=projected/total if total else 0.,
                                        energy_rrs=reference/total if total else 0.))
    return {i: np.stack(g).astype(float) for i, g in result.items()}, diagnostics


@dataclass
class Layer:
    index: str
    ref: np.ndarray
    pool: np.ndarray
    options: list
    history: np.ndarray
    current: np.ndarray
    projected_history: np.ndarray


def candidate_layers(p):
    layers = []
    for i, adapter in p.model.adapters.items():
        ref = adapter.A.detach().cpu().numpy().copy()
        h = p.s['history'].raw[i].numpy()
        s = p.s['pending'][i].numpy()
        packets = np.stack(p.packets.pop(i))
        assert packets.shape == (10, 768, 768) and np.allclose(packets.sum(0), s, atol=1e-9)
        pool, options, c = choice.make_pool(ref, packets, h, p.ridge[i])
        assert pool.shape[1] <= 42 and len(options) <= 121
        layers.append(Layer(i, ref, pool, options, h, s, c))
    return layers


def deploy(layers, tables, picks, fit_grad, weights):
    """Recheck the matrices after casting. The same D is used for J and the guard."""
    updates, details = {}, []
    risk, ortho, h_ratio, s_ratio = 0., 0., 0., np.inf
    for layer, table, k in zip(layers, tables, picks, strict=True):
        i, z = layer.index, layer.options[k]
        basis = (layer.pool @ z).T.astype('f') if k else layer.ref
        steps, _ = choice.equalized_step(fit_grad[i] @ z, LR)
        fed = np.einsum('j,jbdr->bdr', weights, steps).astype('f')
        a, d, a0 = basis.astype(float), fed.astype(float), layer.ref.astype(float)
        h = a @ layer.history @ a.T
        risk += float(np.sum((d @ h)*d))
        hr = np.trace(h) / np.trace(a0 @ layer.history @ a0.T)
        sr = np.trace(a @ layer.current @ a.T) / np.trace(a0 @ layer.current @ a0.T)
        err = np.abs(a @ a.T - np.eye(32)).max()
        assert np.isfinite([hr, sr, risk, err]).all()
        h_ratio, s_ratio, ortho = max(h_ratio, hr), min(s_ratio, sr), max(ortho, err)
        updates[i] = (torch.from_numpy(basis), *torch.from_numpy(fed).unbind(0))
        details.append(dict(layer=int(i), width=layer.pool.shape[1], candidates=len(layer.options),
                            pick=k, rotation_deg=np.degrees(np.arccos(np.clip(
                                1.-.5*np.linalg.norm(z-layer.options[0])**2, -1., 1.))),
                            historical_ratio=hr, current_ratio=sr, orthogonality=err,
                            predicted_risk=table.history[k]))
    return updates, details, dict(risk=risk, max_h=h_ratio, min_s=s_ratio, max_orthogonality=ortho)


def select(p, fit, query, weights, head, log):
    layers = candidate_layers(p)
    pools = {layer.index: layer.pool for layer in layers}
    log('pools', [len(layer.options) for layer in layers])
    fg, _ = gradients(p, fit, head, pools, False)
    qg, diag = gradients(p, query, head, pools, True)
    log('probes ready')
    tables = []
    for layer in layers:
        p.budget()
        tables.append(choice.score_layer(layer.options, layer.projected_history, fg[layer.index],
                                         qg[layer.index], weights, lr=LR))
    ceiling = sum(t.ceiling for t in tables)
    assert np.isfinite(ceiling).all()
    result = {}
    for arm in ARMS:
        p.budget()
        picks, status = ([0]*len(layers), 'reference') if arm == 'rrs' else choice.solve(tables, weights, arm)
        matrices, details, cert = deploy(layers, tables, picks, fg, weights)
        if arm == 'rrs':
            reference_risk = cert['risk']
        passed = (cert['max_orthogonality'] <= 1e-5 and cert['min_s'] >= .99-1e-5
                  and cert['max_h'] <= 1+1e-5 and cert['risk'] <= reference_risk*(1+1e-5))
        if not passed:
            assert arm != 'rrs'
            picks, status = [0]*len(layers), 'fp32_guard'
            matrices, details, cert = deploy(layers, tables, picks, fg, weights)
        cap = sum(t.capacity[j] for t, j in zip(tables, picks))
        own = sum(t.self_gain[j] for t, j in zip(tables, picks))
        gain = sum(t.gain[j] for t, j in zip(tables, picks))
        client = [dict(**d, B=b, C=c, L=l, U=u) for d, b, c, l, u in zip(diag, ceiling, cap, own, gain)]
        cert.update(status=status, changed=sum(k != 0 for k in picks), risk_ratio=cert['risk']/reference_risk)
        log('selected', arm, status, cert['changed'], 'weighted', float(weights @ gain),
            'minimum relative', min(gain/ceiling) if min(ceiling) > 0 else None)
        result[arm] = matrices, details, cert, client
    return result
