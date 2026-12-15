"""Read-only last-block probes. No optimizer or parameter updates on a candidate path."""
from pathlib import Path
import os
import csv
import time
import math
import json
import torch
import torch.nn.functional as F

# The neighboring frozen worker supplies its archived restore and readout code.
import worker as replay
from research.route_compare_20261102.pilot import split_support_query
from limits import guard
from fcl.adapter_factors import install_factors
from research.rrs_compression.codec import encode, decode
from research.stat_ablation.oat import lda
from research.stat_ablation.oat_replay import packed
from research.stat_ablation.oat_oracle import dense_stats
from reports.transport_width_20261206.replay import choose_weights

ROOT = Path.cwd()
D, HEADS, DH, N = 768, 12, 64, 20
now = lambda: int(time.time())


def log(*args):
    print(now(), *args, flush=True)


def save(name, rows):
    path = ROOT/name
    with path.with_suffix('.writing').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp = path.with_suffix('.writing')
    if path.exists():
        # A restart must regenerate the same forecasts before scoring.
        if tmp.read_text() != path.read_text():
            raise RuntimeError('existing sealed file differs: '+name)
        tmp.unlink()
    else:
        tmp.replace(path)
        path.chmod(0o400)


def bank(seed, t, factors):
    a, _, b = factors['layers']['11']
    u, s, vh = torch.linalg.svd(b.double()@a.double(), full_matrices=False)
    rank = int((s > D*torch.finfo(torch.float64).eps*s[0]).sum())
    assert rank == 32 and s[0] > 0, (rank, s[:3])
    u, s, vh = u[:, :rank], s[:rank], vh[:rank]
    gen = torch.Generator().manual_seed(51000+100*seed+t)
    mats = []
    for n in range(6):
        ix = torch.randperm(rank, generator=gen) if n else torch.arange(rank)
        for offset in [0, n+1]:
            mats.append((u.roll(offset, dims=1)*s[ix])@vh)
    mats = torch.stack(mats)
    err = float((mats[0]-b.double()@a.double()).abs().max())
    norm = mats.norm(dim=(1, 2))
    assert err < 1.e-9 and (norm/norm[0]-1).abs().max() < 1.e-10
    return mats.cuda(), rank, err


def finish(net, x, u):
    block = net.blocks[-1]
    y = x+block.drop_path1(block.ls1(block.attn.proj_drop(block.attn.proj(u))))
    y = y+block.drop_path2(block.ls2(block.mlp(block.norm2(y))))
    return F.normalize(net.norm(y), dim=-1)


def dv(h, mat):
    # h[i,a,:] = sum_j attention(i, CLS, j, head=a) * norm1(x_ij)
    return torch.bmm(h.transpose(0, 1), mat.reshape(HEADS, DH, D).transpose(1, 2)
                     ).transpose(0, 1).reshape(-1, D)


def features(net, cache, mat=None, tangent=False):
    x, u, h = cache
    if mat is None:
        return finish(net, x, u)
    change = dv(h, mat.float())
    if tangent:
        return torch.func.jvp(lambda a: finish(net, x, a), (u,), (change,))[1]
    return finish(net, x, u+change)


def capture(p, idslist, split, grams=False, test_mat=None):
    net = p.model.backbone
    block = net.blocks[-1]
    att = block.attn
    assert not net.training and att.num_heads == HEADS
    slot = {}
    def bx(module, args):
        slot['x'] = args[0][:, 0].contiguous()
    def qkv(module, args, z):
        x = args[0]
        if grams and not slot.get('rechecking'):
            t = x[slot['selected'], 1:].reshape(-1, D).double()
            if len(t):
                slot['gram'].add_(t.T@t)
        q, k, _ = z.reshape(len(x), x.size(1), 3, HEADS, DH).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = att.q_norm(q[:, :, :1]), att.k_norm(k)
        prob = ((q*att.scale)@k.transpose(-1, -2)).softmax(-1).squeeze(-2)
        slot['h'] = prob@x
        slot['m'] = x[:, 1:].mean(dim=1)
    def proj(module, args):
        slot['u'] = args[0][:, 0].contiguous()
    hooks = [block.register_forward_pre_hook(bx), att.qkv.register_forward_hook(qkv),
             att.proj.register_forward_pre_hook(proj)]
    keep, zs, ys, ms, lengths = [], [], [], [], []
    hist = torch.zeros(D, D, dtype=torch.double)
    traces = {}
    check = 0.
    try:
        for client, ids in enumerate(idslist):
            if not ids:
                continue
            lengths.append(len(ids))
            if grams:
                slot['gram'] = torch.zeros(D, D, device='cuda', dtype=torch.double)
                members = set(grams[client])
                assert members.issubset(ids)
                cursor = 0
            for x, y in p.loader(p.raw[split], ids, p.cfg['batch']):
                if grams:
                    slot['selected'] = torch.tensor([idx in members for idx in ids[cursor:cursor+len(x)]],
                                                    device='cuda', dtype=torch.bool)
                    cursor += len(x)
                inputs = p.test_tf(x.to(p.device))
                z = F.normalize(net.forward_features(inputs)[:, 0], dim=1)
                row = tuple(slot[k].clone() for k in ('x', 'u', 'h'))
                if not keep and test_mat is not None:
                    def add_v(module, args, out):
                        a, b, c = out.chunk(3, dim=-1)
                        return torch.cat((a, b, c+F.linear(args[0], test_mat.float())), dim=-1)
                    slot['rechecking'] = True
                    probe = att.qkv.register_forward_hook(add_v)
                    try:
                        ref = F.normalize(net.forward_features(inputs)[:, 0], dim=1)
                    finally:
                        probe.remove()
                        slot.pop('rechecking')
                    check = float((features(net, row, test_mat)-ref).abs().max())
                    assert check < 1.e-5, check
                keep.append(row)
                zs.append(z)
                ys.append(y)
                ms.append(slot['m'])
            if grams:
                traces[client] = float(slot['gram'].trace())
                hist += decode(encode(slot['gram'], rank=64))[0]
    finally:
        for hook in hooks:
            hook.remove()
    z, y = torch.cat(zs), torch.cat(ys)
    cache = tuple(torch.cat(c) for c in zip(*keep))
    base_err = float((features(net, cache)-z).abs().max())
    assert base_err < 1.e-5, base_err
    return dict(z=z, y=y, cache=cache, patch=torch.cat(ms), hist=hist, lengths=lengths,
                traces=traces, error=max(base_err, check))


def pairs(data, z=None):
    z = (data['z'] if z is None else z).cpu()
    return list(zip(z.split(data['lengths']), data['y'].split(data['lengths']), strict=True))


def birth(net, data, stage):
    """Exact dense, uncompressed signed class-pair Jacobian at the birth model."""
    z = data['z'].double()
    y = data['y'].cuda()-(stage-1)*N
    counts = torch.bincount(y, minlength=N).double()
    assert len(counts) == N and min(counts)>0
    labels = F.one_hot(y, N).double()
    means = (labels.T@z)/counts[:, None]
    residual = z-means[y]
    s = (residual.T@residual)/len(z)
    rho = .1*s.trace()/D+1.e-6
    prec = torch.linalg.inv(s+rho*torch.eye(D, device=z.device, dtype=z.dtype))
    cross = (means@prec)@means.T
    dist = cross.diag()[:, None]+cross.diag()[None, :]-2*cross
    idx = dist.fill_diagonal_(torch.inf).argmin(1)
    assert not (idx == torch.arange(N, device=z.device)).any()
    d = means-means[idx]
    v = d@prec
    m = (labels.T@data['patch'].double())/counts[:, None]
    a = labels/counts
    a = 2*(a-a[:, idx]-(residual@v.T)/len(z))
    x, u, h = data['cache']
    outs = []
    with torch.enable_grad():
        u = u.detach().requires_grad_(True)
        yout = finish(net, x, u)
        for i in range(N):
            seed = (a[:, i, None]*v[i]).float()
            grad = torch.autograd.grad(yout, u, seed, retain_graph=i+1<N)[0]
            g = torch.bmm(grad.reshape(-1, HEADS, DH).permute(1, 2, 0).double(),
                          h.transpose(0, 1).double()).reshape(D, D)
            outs.append(g)
    return dict(v=v, d=d, s=s, patch=m-m[idx], g=torch.stack(outs), idx=idx,
                backcheck=(a[:, 0], v[0]))


def advance(old, maps):
    (a, _), (b, _) = maps
    a, b = a.cuda(), b.cuda()
    for group in old:
        group['d'] = group['d']@a.T
        group['s'] = b@group['s']@b.T


def join(groups):
    return {k:torch.cat([g[k] for g in groups]) for k in ('v','d','g','idx','patch')}


def tangent_operator(pre, state, R):
    # From per-client data, the aggregate linear derivative of both ridge fits.
    before = pairs(pre)
    weights, band, _ = choose_weights([(z.double(), None) for z, _ in before], state)
    x = pre['z'].double()@R.cuda().double()
    def coeff(w):
        n = w.sum()
        xc = x-(w@x)/n
        cov = xc.T@(w[:, None]*xc)
        ridge = .1*cov.trace()/64+n*1.e-6
        return torch.linalg.solve(cov+ridge*torch.eye(64, dtype=x.dtype, device=x.device),
                                  xc.T*w)
    return coeff(torch.cat(weights).cuda()), coeff(torch.ones_like(x[:, 0])), band


def transport_tangent(g, old, R, operators, dz):
    # The common offset cancels inside each paired contrast.
    alpha, beta, _ = operators
    rd = g['d']@R
    sv = torch.cat([o['v']@o['s'] for o in old])
    dm = rd@(alpha@dz.double())
    cs = (sv@R)@(beta@dz.double())
    return 2*((dm-cs)*g['v']).sum(-1)


def finite_from_map(groups, maps):
    (a, _), (b, _) = maps
    a, b = a.cuda(), b.cuda()
    out = []
    for o in groups:
        v, d, s = o['v'], o['d'], o['s']
        h = v@b
        out.append(2*((d@a.T-d)*v).sum(1)-((h@s)*h-(v@s)*v).sum(1))
    return torch.cat(out)


def readout(p, data, z, t, state, mu):
    start, end = pairs(data), pairs(data, z)
    packets = packed(p, start, end, t)
    nxt, centers, maps = replay.actual(packets, start, end, state, mu, N)
    _, w, b = lda(centers, nxt['scatter'], nxt['counts'].sum())
    return nxt, centers, maps, (w.float(), b.float())


def risks(g, hist, U, h):
    gt = (g['g'].flatten(1)@U.flatten()).reshape(-1, N)
    ht = h.reshape(-1, N)
    # Mean squared distance over all nonzero cyclic shifts within each cohort.
    shuffled = torch.stack([(gt-ht.roll(j, dims=1)).square().mean() for j in range(1, N)])
    vals = {'H': ((U@hist)*U).sum(), 'C': (g['patch']@U.T).square().sum(1).mean(),
            'G': gt.square().mean(), 'T': ht.square().mean(), 'D': (gt-ht).square().mean(),
            'P': shuffled.mean()}
    assert all(torch.isfinite(x) for x in vals.values())
    return {k:float(x) for k, x in vals.items()}


def seed_key(seed):
    return ('ir', 'rrs', seed, 'equal')


def load(seed):
    key = seed_key(seed)
    ref = replay.selected(key)
    replay.check_source(key, ref)
    pilot, _, state, _ = replay.restore(key, ref)
    pilot.model.requires_grad_(False)
    return pilot, state


def train_cache(p, t, grams=False, probe=None):
    return capture(p, p.manifest['partitions']['train'][t-1], 0, grams, probe)


def payload(seed, t):
    return torch.load(replay.paths(seed_key(seed), t), weights_only=True, map_location='cpu')


def verify_terminal(p, seed, t):
    end = torch.load(replay.paths(seed_key(seed), t).with_name('latest.pt'),
                     weights_only=False, map_location='cpu', mmap=True)
    suffix = '.attn.qkv.base.weight'
    e = max(float((a.base.weight.cpu()-end['model']['backbone.blocks.'+name+suffix]).abs().max())
            for name, a in p.model.adapters.items())
    assert e == 0, e
    hist = end['state']['history'].raw['11'].double().cpu()
    return e, hist


def heads_for(p, t, seed, groups, buf, state, mu, U, hist):
    net = p.model.backbone
    warm = join(groups)
    coeff = tangent_operator(buf, state, p.R)
    R = p.R.double().cuda()
    sealed, heads, values = [], [], []
    # Include a true no-write counterfactual; new statistics still enter the head.
    _, _, _, ref = readout(p, buf, buf['z'], t, state, mu)
    heads.append(ref)
    for j, mat in enumerate(U):
        dz = features(net, buf['cache'], mat, tangent=True)
        h = transport_tangent(warm, groups, R, coeff, dz)
        vals = risks(warm, hist, mat, h)
        if j % 2:
            assert abs(vals['H']/sealed[-1]['H']-1) < 1.e-8
            assert abs(vals['C']/sealed[-1]['C']-1) < 1.e-8
            for tag in ('H', 'C'):
                vals[tag] = sealed[-1][tag]
        z = features(net, buf['cache'], mat)
        _, _, maps, head = readout(p, buf, z, t, state, mu)
        heads.append(head)
        values.append(finite_from_map(groups, maps).cpu())
        sealed.append(dict(seed=seed, stage=t, candidate=j, pair=j//2, **vals))
    # Check analytic differentiation independently using the affine sufficient
    # statistics at exactly the same operating point, without the wire rounding.
    from reports.transport_width_20261206.replay import fit, nested_basis
    items = list(zip([v[0].double() for v in pairs(buf)],
                     dz.double().cpu().split(buf['lengths']), strict=True))
    w, band, _ = choose_weights(items, state)
    ext = nested_basis()
    m1 = fit(items, ext, w)[0][64]
    m2 = fit(items, ext, None if math.isinf(band) else
             [torch.ones_like(v) for v in w])[0][64]
    def path(sign):
        def linearize(ab):
            a, b = ab
            eye = torch.eye(D, dtype=torch.double)
            return (eye+(a-eye)*sign, b*sign)
        return finite_from_map(groups, (linearize(m1), linearize(m2)))
    numerical = (path(1.)-path(-1.))*.5
    deriv_err = float((h-numerical).norm()/h.norm().clamp_min(1.e-10))
    assert deriv_err < 1.e-4, deriv_err
    memo = (U.cpu(), heads, torch.stack(values), warm['v'].cpu(), warm['idx'].cpu())
    return sealed, memo, coeff[2], deriv_err


def predict(seed):
    key = seed_key(seed)
    p, state = load(seed)
    net = p.model.backbone
    src = replay.folder('BASE'+str(seed))
    cp = torch.load(src/'src/runs/rrs_shared/T1.pt', map_location='cpu',
                    weights_only=False, mmap=True)
    hist = cp['state']['history'].raw['11'].double().cpu().clone()
    assert cp['state']['history'].committed == {0}
    del cp
    final = torch.load(replay.paths(key,10).with_name('latest.pt'),
                       map_location='cpu', weights_only=False, mmap=True)['state']
    refs = {(x['task'],x['client']):x['original_trace'] for x in final['rrs_compression_records']
            if x['layer']=='11'}
    size = {x['task']:x['samples'] for x in final['stats_records'] if x['kind']=='RRS'}
    del final
    mu = state['means']
    initial = train_cache(p, 1)
    groups = [birth(net, initial, 1)]
    tokens = len(initial['y'])*net.patch_embed.num_patches
    logs, rows, plans = [], [], {}
    reference = initial
    for t in range(2, 11):
        log('predict', seed, t, guard())
        f = payload(seed, t)
        mats, rank, reconstruction = bank(seed, t, f)
        # Independent JVP / VJP identity in the physical V matrix.
        o = groups[-1]
        a, v = o['backcheck']
        dz = features(net, reference['cache'], mats[0], tangent=True)
        direct = a@(dz.double()@v)
        back = (o['g'][0]*mats[0]).sum()
        ge = float((back-direct).abs()/max(1., abs(float(direct))))
        assert ge < 1.e-4, (direct, back, ge)
        del reference
        # RRS used the within-client support split only. The statistic head
        # and class-conditional quantities use all current training images.
        support,_ = split_support_query(p.manifest,t-1,10,20,p.cfg['route']['split_seed'])
        n_support = sum(map(len,support))
        assert n_support == size[t-1]
        pre = train_cache(p, t, support, mats[0])
        trace_err = max(abs(value/refs[t-1,k]-1) for k,value in pre['traces'].items())
        log('checked',seed,t,n_support,trace_err)
        assert trace_err < 1.e-5,trace_err
        q, memo, band, de = heads_for(p, t, seed, groups, pre, state, mu, mats,
                                      hist.cuda()/tokens)
        rows.extend(q)
        plans[t] = memo
        hist += pre['hist']
        tokens += n_support*net.patch_embed.num_patches
        install_factors(p.model, f, t)
        reference = train_cache(p, t)
        assert torch.equal(pre['y'], reference['y'])
        state, mu, maps, _ = readout(p, pre, reference['z'], t, state, mu)
        if t < 10:
            advance(groups, maps)
            groups.append(birth(net, reference, t))
        for obj in p.model.adapters.values():
            obj.merge()
        logs.append(dict(seed=seed,stage=t,rank=rank,step=float(mats[0].norm()),
                         band=band,svd_max_abs=reconstruction,train_feature_max_abs=pre['error'],
                         birth_check=ge,transport_check=de,old_pairs=N*(t-1),
                         train_n=len(pre['y']),support=n_support,trace_rel=trace_err,
                         history_tokens_before=tokens-n_support*net.patch_embed.num_patches))
        del pre
    terminal, exact = verify_terminal(p, seed, 10)
    diff = float((hist-exact).norm()/exact.norm())
    assert diff < 1.e-5, diff
    assert len(rows)==108 and p.accesses['test_loaded']==0
    for row in logs:
        row.update(final_qkv_max_abs=terminal,final_history_rel=diff,test_before_lock=0)
    save(f'checks{seed}.csv', logs)
    save(f'predictions{seed}.csv', rows)
    log('sealed', seed, len(rows), guard(), 'terminal', terminal, 'history', diff)
    return plans


def realized(z, labels, v, rivals):
    out = []
    for start in range(0, len(v), N):
        keep = (labels >= start) & (labels < start+N)
        data = z[keep].double()
        y = labels[keep]-start
        one = F.one_hot(y, N).double()
        assert (one.sum(0)>0).all()
        mu = (one.T@data)/one.sum(0)[:, None]
        w = v[start:start+N]
        d = mu-mu[rivals[start:start+N]]
        out.append(2*(w*d).sum(-1)-((data-mu[y])@w.T).square().mean(0))
    return torch.cat(out)


def outcome(z, head, y, cut):
    logits = F.linear(z, head[0].cuda(), head[1].cuda())
    assert torch.isfinite(logits).all()
    all_ok = logits.argmax(1)==y
    scores = logits[:, :cut].clone()
    pred = scores.argmax(1)
    true = scores.gather(1,y[:,None]).flatten()
    scores.scatter_(1,y[:,None],-torch.inf)
    return pred, all_ok, (true-scores.amax(1)).double()


def evaluate(seed, plans):
    lock = ROOT/f'predictions{seed}.csv'
    assert len(list(csv.DictReader(lock.open())))==108
    locktime = lock.stat().st_mtime_ns
    p, _ = load(seed)
    net = p.model.backbone
    observations, checks = [], []
    for t in range(2,11):
        before = time.time_ns()
        assert before > locktime
        log('score', seed, t, guard())
        U, heads, maps, v, idx = plans[t]
        U, maps, v, idx = [w.cuda() for w in (U, maps, v, idx)]
        cut = (t-1)*N
        sample = capture(p,[p.ids('test', j) for j in range(t-1)],1,False,U[0])
        y = sample['y'].cuda()
        assert len(y) == int(replay.selected(seed_key(seed))[t]['old_n'])
        assert max(y)<cut
        pred, all_ok, gap = outcome(sample['z'], heads[0], y, cut)
        truth0 = realized(sample['z'],y,v,idx)
        ok = pred==y
        last = (y >= cut-N)
        # Both members of each directed pair are in the same birth cohort.
        near = idx[y]+(y//N)*N
        for j,mat in enumerate(U):
            z = features(net, sample['cache'], mat)
            guess, seen, margins = outcome(z, heads[j+1], y, cut)
            truth = realized(z, y, v, idx)
            resid = truth-truth0-maps[j]
            good = guess==y
            lost = ok & ~good
            gain = ~ok & good
            same = lost & (guess//N == y//N)
            covered = lost & (guess==near)
            delta = ok.long()-good.long()
            assert int(delta.sum()) == int(lost.sum()-gain.sum())
            observations.append(dict(seed=seed,stage=t,candidate=j,pair=j//2,
                n=len(y),base_hits=int(ok.sum()),hits=int(good.sum()),lost=int(lost.sum()),
                gained=int(gain.sum()),loss=int(delta.sum()),same_cohort=int(same.sum()),
                chosen_neighbor=int(covered.sum()),base_seen=int(all_ok.sum()),seen=int(seen.sum()),
                seen_loss=int(all_ok.sum()-seen.sum()),gap_loss=float((gap-margins).mean()),
                mismatch=float(resid.square().mean()),recent_n=int(last.sum()),
                recent_loss=int(delta[last].sum()),earlier_n=int((~last).sum()),
                earlier_loss=int(delta[~last].sum()),recent_mismatch=float(resid[-N:].square().mean()),
                earlier_mismatch=float(resid[:-N].square().mean()) if t>2 else ''))
        checks.append(dict(seed=seed,stage=t,test_feature_max_abs=sample['error'],
                           lock_before_test=int(before>locktime),test_n=len(y)))
        install_factors(p.model,payload(seed,t),t)
        for obj in p.model.adapters.values():
            obj.merge()
        del sample
    assert p.accesses['train_loaded']==0 and p.accesses['test_loaded']==sum(x['test_n'] for x in checks)
    assert lock.stat().st_mtime_ns==locktime
    save(f'testchecks{seed}.csv',checks)
    save(f'observed{seed}.csv',observations)
    log('scored',seed,guard(),int(torch.cuda.max_memory_allocated()))


@torch.no_grad()
def main():
    assert __debug__ and torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().replace('gpu-', '') == os.environ['CUDA_VISIBLE_DEVICES'][4:].lower()
    replay.setup()
    replay.Indexed.__getitem__ = replay.lookup
    for s in range(3):
        if (ROOT/f'observed{s}.csv').exists():
            continue
        log('start', s, guard())
        plans = predict(s)
        torch.cuda.empty_cache()
        evaluate(s,plans)
        del plans
        torch.cuda.empty_cache()
    log('complete',guard())


if __name__ == '__main__':
    main()
