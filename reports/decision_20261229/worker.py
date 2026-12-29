"""Subset of sync_compatibility_20261215.worker for the frozen archive."""
import math
import os
from pathlib import Path
import torch
from fcl.data import Indexed
from research.stat_ablation.statistics import merge
from reports.transport_width_20261206.replay import choose_weights, fit, nested_basis


def paths(key,t):
    data,basis,seed,arm=key
    assert (data,basis,arm)==('ir','rrs','equal')
    return Path(os.environ[f'PATH{seed+2}'])/f'factors_{t:02}.pt'


# Pixel cache is local to a process and to a dataset. It preserves the original
# float conversion and every mini-batch boundary. Never saved to disk.
GET = Indexed.__getitem__
PIXELS = {}
SIGNATURE = None


def attach(raw):
    global SIGNATURE
    signature = tuple(tuple(map(str,d.paths)) for d in raw) if hasattr(raw[0],'paths') else None
    if signature != SIGNATURE or signature is None:
        PIXELS.clear()
        SIGNATURE=signature
    for split,d in enumerate(raw):
        d.slot=split


def lookup(self,i):
    k=(self.raw.slot,self.indices[i])
    if k not in PIXELS:
        x,y=GET(self,i)
        tmp=x.mul(255).round().to(torch.uint8).contiguous()
        if not torch.equal(tmp.float().div_(255.),x):
            raise ArithmeticError('Input conversion changed a pixel')
        PIXELS[k]=(tmp,int(y))
        return x,y
    tmp,y=PIXELS[k]
    assert y==self.raw.targets[k[1]]
    return tmp.float().div_(255.),y


def actual(packets,pre,post,state,mu,cpt):
    basis=nested_basis()
    nxt,_,_,_,(T,b)=merge(packets,state,basis[:,:64].contiguous(),mode='full',return_map=True)
    pairs=[]
    for (x,y),(z,label) in zip(pre,post,strict=True):
        assert torch.equal(y,label)
        pairs.append((x.double(),z.double()-x.double()))
    weights,band,_=choose_weights(pairs,state)
    A,d=fit(pairs,basis,None if math.isinf(band) else weights)[0][64]
    updated=torch.cat((mu @ A.T+d,nxt['means'][-cpt:]))
    return nxt,updated,((A,d),(T,b))
