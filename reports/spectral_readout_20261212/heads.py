"""Server classifiers from the same OAT64 centers and compressed Full scatter."""
import csv
import os
from pathlib import Path

import torch
from torch.nn.functional import linear

from research.stat_ablation.oat import lda

FIELDS = ('samples','hits','old_n','new_n','old_hits','new_hits','old_within_hits',
          'old_to_new','new_to_old')


def classifiers(means, state):
    precision, w, b = lda(means, state['scatter'], state['counts'].sum())
    center = means.double().mean(0)
    centered = means.double()-center
    normal = centered @ precision
    radii = (centered*normal).sum(1).sqrt()
    if not (radii.isfinite() & (radii>0)).all():
        raise ArithmeticError('invalid radius')
    angular = normal / radii[:, None]
    return {'lda':(w,b), 'angle':(angular, -(angular @ center))}, radii


def archived(data, seed, arm, t):
    key = 'control.csv' if data=='ir' else 'secondary.csv'
    with (Path(os.environ['COHORT_ROOT'])/key).open() as f:
        matching = [r for r in csv.DictReader(f) if r.get('basis','rrs')=='rrs' and
                    r.get('condition','cifar')=='cifar' and r['arm']==arm and
                    (int(r['seed']),int(r['stage']))==(seed,t)]
    assert len(matching)==1, (seed,arm,t)
    return {k:int(matching[0][k]) for k in FIELDS}


def count(scores, labels, cut, base):
    pred = scores.argmax(1)
    old = labels < cut
    seen = pred==labels
    n = int(old.sum())
    h = int(seen.sum())
    return dict(samples=len(labels),hits=h,old_n=n,new_n=len(labels)-n,
                old_hits=int(seen[old].sum()),new_hits=int(seen[~old].sum()),
                old_within_hits=int((scores[old,:cut].argmax(1)==labels[old]).sum()) if cut else 0,
                new_within_hits=int((scores[~old,cut:].argmax(1)+cut==labels[~old]).sum()),
                old_to_new=int((old & (pred>=cut)).sum()),new_to_old=int((~old & (pred<cut)).sum()),
                old_gain=int((old & seen & ~base).sum()), old_loss=int((old & ~seen & base).sum()),
                new_gain=int((~old & seen & ~base).sum()), new_loss=int((~old & ~seen & base).sum()))


def score(z,y,means,state,data,seed,arm,t,device,verify=True):
    cpt = 20 if data=='ir' else 10
    cut = (t-1)*cpt
    assert len(means)==cut+cpt and int(y.max()) < len(means)
    heads,radii = classifiers(means,state)
    x = z.float().to(device)
    logits = {k:linear(x,w.float().to(device),b.float().to(device)).cpu() for k,(w,b) in heads.items()}
    if t == 1:
        logits['angle'] = logits['lda']
    base = logits['lda'].argmax(1) == y
    assert all(v.isfinite().all() for v in logits.values())
    rows = []
    for mode,values in logits.items():
        c = count(values,y,cut,base)
        if mode=='lda' and verify:
            expected = archived(data,seed,arm,t)
            miss = {k:(c[k],v) for k,v in expected.items() if c[k]!=v}
            if miss:
                raise ValueError((data,seed,arm,t,'archived count mismatch',miss))
        if mode=='angle':
            assert c['old_hits']-rows[0]['old_hits']==c['old_gain']-c['old_loss']
            assert c['new_hits']-rows[0]['new_hits']==c['new_gain']-c['new_loss']
        rows.append(dict(dataset=data,seed=seed,arm=arm,stage=t,head=mode,**c,
                         old_radius=float(radii[:cut].mean()) if cut else None,
                         new_radius=float(radii[cut:].mean()),device=device))
    return rows


def export(path,rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,path)
