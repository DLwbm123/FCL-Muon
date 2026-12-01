"""Old-class-weighted transport with additive client statistics."""

import math

import torch


def lda(means, scatter, count, ridge=.1, floor=1e-6):
    covariance = scatter.double() / count
    d = covariance.shape[0]
    identity = torch.eye(d, dtype=covariance.dtype, device=covariance.device)
    chol = torch.linalg.cholesky(covariance + (ridge * covariance.trace() / d + floor) * identity)
    weights = torch.cholesky_solve(means.double().T, chol).T
    bias = -.5 * (weights * means).sum(1)
    return torch.cholesky_inverse(chol), weights, bias


def mahalanobis_min(z0, precision, weights, bias):
    z0 = z0.double()
    return ((z0 @ precision * z0).sum(1) - 2 * (z0 @ weights.T + bias).amax(1)).clamp_min(0)


def local_sums(z0, z, projection, old_model, bandwidths):
    z0, z, projection = z0.double(), z.double(), projection.double()
    h, delta = z0 @ projection, z-z0
    distances = mahalanobis_min(z0, *old_model)
    packets = {}
    for h2 in bandwidths:
        w = torch.ones_like(distances) if math.isinf(h2) else (
            (-(distances-z0.shape[1])/(2*h2)).clamp(-700.,700.).exp())
        packets[h2] = dict(S0=w.sum(), S0_2=w.square().sum(),
                           s_h=w @ h, s_d=w @ delta,
                           S_hh=h.T @ (w[:,None]*h), S_dh=delta.T @ (w[:,None]*h))
    return packets


def finalize(packet, projection, ridge=.1, floor=1e-6):
    s0 = packet["S0"]
    if not bool((s0>0) & torch.isfinite(s0) & torch.isfinite(packet["S0_2"])):
        raise ValueError("Invalid OAT weight moments")
    hm, dm = packet["s_h"]/s0, packet["s_d"]/s0
    hh = packet["S_hh"]/s0 - torch.outer(hm,hm)
    dh = packet["S_dh"]/s0 - torch.outer(dm,hm)
    q, d = projection.shape[1], projection.shape[0]
    eye = torch.eye(q,dtype=hh.dtype,device=hh.device)
    lu = ridge*hh.trace()/q+floor
    u = torch.linalg.solve(hh+lu*eye,dh.T).T
    transform = torch.eye(d,dtype=u.dtype,device=u.device)+u @ projection.double().T
    return transform, dm-u @ hm, float(s0*(s0/packet["S0_2"]))


def fit_grid(client_packets, projection):
    return {band: finalize({key: sum(c[band][key] for c in client_packets)
                            for key in client_packets[0][band]}, projection)
            for band in client_packets[0]}


def select_bandwidth(grid, q):
    return min((band for band, (_,_,ess) in grid.items() if ess>=10*q), default=math.inf)
