"""One common spherical coordinate system for participating clients."""
import torch
import torch.nn.functional as F
from measure import local_packet


def sufficient(groups, classes):
    packets = []
    for z,y in groups:
        n,u = local_packet(z,y,classes)
        assert n.shape==(classes,) and int(n.sum())==len(z)
        packets.append((n,u.float()))
    return packets


def aggregate(packets):
    n = sum(c for c,_ in packets)
    u = sum(s.double() for _,s in packets)
    if not (n>0).all():
        raise ValueError('uncovered current class')
    return n, u/n[:,None]


def whitening(state):
    cov = state['scatter'].double()/state['counts'].sum()
    reg = .1*cov.diagonal().mean()+1e-6
    val, vec = torch.linalg.eigh(cov)
    if not ((val+reg)>0).all():
        raise ArithmeticError('invalid previous covariance')
    return (vec*(val+reg).rsqrt()) @ vec.T


def encode(x,center,frame):
    return F.normalize((x-center)@frame.T,dim=-1)


def construct(history,packets,frame,k_clients):
    n,now = aggregate(packets)
    means = torch.cat((history,now))
    center = means.mean(0)
    directions = encode(means,center,frame).float()
    err = float((directions.norm(dim=1)-1.).abs().max())
    if not err <= 1e-5 or not torch.isfinite(frame).all():
        raise ArithmeticError('degenerate frame')
    old = len(history)
    added = dict(class_sums_upload=sum(c.numel()*c.element_size()+s.numel()*s.element_size()
                                       for c,s in packets),
                 frame_download=k_clients*(frame.numel()+center.numel()+directions[:old].numel())*4)
    return dict(center=center.float(),frame=frame.float(),past=directions[:old].clone(),
                initial=directions[old:].clone()),added,err


def logits(z,rows,transform):
    # Stable all-label partition. Every new row is the same live parameter that
    # the original client head optimizer updates and FedAvg aggregates.
    q = encode(z,transform['center'],transform['frame'])
    directions = torch.cat((transform['past'],rows))
    return F.linear(q,F.normalize(directions,dim=1))
