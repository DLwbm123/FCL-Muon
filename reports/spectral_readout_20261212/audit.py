"""Pre-update training-fold coverage and gradient checks, no test examples."""
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from basis import sufficient, aggregate, whitening, construct, logits
from heads import classifiers, export
from measure import advance, allocate
from safety import guard


def inspect(older,prev,old,seed,t):
    c=20
    cut=(t-1)*c
    groups = [(z,y.long()-cut,allocate(y.long(),5,seed,t,k)) for k,(z,y) in enumerate(older)]
    assert all(int(y.min())>=0 and int(y.max())<c for _,y,_ in groups)
    history_frame = whitening(prev)
    seen = sum(len(y.unique()) for _,y,_ in groups)
    other = miss = n = old_competitor = predicted = diff = 0
    soft = grad = 0.
    unit = maximum = 0.
    for fold in range(5):
        fit = [(z[f!=fold],y[f!=fold]) for z,y,f in groups]
        packets = sufficient(fit,c)
        counts, centers = aggregate(packets)
        tr,_,err = construct(old,packets,history_frame,len(groups))
        unit = max(err,unit)
        zfit,yfit = [torch.cat(v) for v in zip(*fit)]
        assert torch.equal(counts, torch.bincount(yfit,minlength=c))
        direct = torch.stack([zfit[yfit==j].double().mean(0) for j in range(c)])
        assert (direct-centers).abs().max()<1e-6
        means = torch.cat((old,centers))
        w,b = classifiers(means,prev)[0]['angle']
        vec, labels = [], []
        for k,(z,y,f) in enumerate(groups):
            keep = f==fold
            loc = y[keep]
            other += int(((counts-packets[k][0])[loc]>0).sum())
            miss += int((packets[k][0][loc]==0).sum())
            vec.append(z[keep])
            labels.append(loc+cut)
        z = torch.cat(vec).float().requires_grad_(True)
        labels = torch.cat(labels)
        rows = tr['initial'].clone().requires_grad_(True)
        values = logits(z,rows,tr)
        loss = F.cross_entropy(16*values,labels,reduction='sum')
        dz, dr = torch.autograd.grad(loss,(z,rows))
        assert torch.isfinite(loss) and all(g.isfinite().all() and g.norm()>0 for g in (dz,dr))
        with torch.no_grad():
            norm = ((z.double()-means.mean(0))@history_frame.T).norm(dim=1)
            high = (z.double()@w.T+b)/norm[:,None]
            maximum = max(maximum,float((values-high).abs().max()))
            pred = values.argmax(1)
            diff += int((pred!=high.argmax(1)).sum())
            old_competitor += int((pred<cut).sum())
            predicted += int((pred==labels).sum())
            soft += float((16.*values.double()).softmax(1)[:,:cut].sum())
            grad += float(dz.norm(dim=1).double().sum())
            n += len(labels)
    assert n==sum(len(y) for _,y in older) and maximum<=1e-4 and unit<=1e-5
    return dict(seed=seed,stage=t,clients=len(groups),classes=c,client_classes=len(groups)*c,
                unsupported=len(groups)*c-seen,samples=n,other_client_positive=other,
                no_local_positive=miss,old_winner=old_competitor,hits=predicted,soft_old_mass=soft/n,
                mean_input_grad=grad/n,max_score_error=maximum,max_norm_error=unit,fp32_changes=diff)


def main():
    start=time.time()
    torch.set_num_threads(4)
    rows=[]
    for seed in (0,1):
        root=Path(os.environ[f'CACHE{seed}'])
        prev=old=None
        for t in range(1,11):
            guard()
            d=torch.load(root/f'cache{t:02}.pt',weights_only=True,mmap=True,map_location='cpu')
            assert d['task']==t
            if t>1:
                rows.append(inspect(d['older'],prev,old,seed,t))
            if t<10:
                prev,old=advance(d['packets'],d['older'] if t>1 else None,d['groups'][-1],prev,old,20)
            del d
            print('done',seed,t,round(time.time()-start,2))
    export(Path('COVERAGE.csv'),rows)
    print('complete',guard(),time.time()-start)


if __name__=='__main__':
    main()
