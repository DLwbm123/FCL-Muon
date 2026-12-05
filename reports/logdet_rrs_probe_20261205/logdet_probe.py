"""Fit the constrained log-det objective in the archived RRS candidate space."""

import torch
import torch.nn.functional as F

from probe import exposure, main, match_exposure


def objective(basis, total, within):
    full_logdet = torch.linalg.slogdet(basis.T @ total @ basis).logabsdet
    within_logdet = torch.linalg.slogdet(basis.T @ within @ basis).logabsdet
    return float(full_logdet-within_logdet)


def tangent(basis, vector):
    return vector-basis @ (basis.T @ vector)


def gradient(basis, total, within):
    full, noise = total @ basis, within @ basis
    first = torch.linalg.solve(basis.T @ full, full.T).T
    second = torch.linalg.solve(basis.T @ noise, noise.T).T
    return tangent(basis, 2*(first-second))


def remove_normal(direction, normal):
    square = normal.square().sum()
    if float(square) > 1e-24:
        direction = direction - normal*((normal*direction).sum()/square)
    return direction


def optimize(s, h, reference, within, total, max_steps=32):
    s, h = s/s.trace(), h/h.trace()
    coverage = exposure(reference, s)
    floor = .99*coverage
    basis = reference
    initial = score = objective(basis, total, within)
    steps = 0
    for _ in range(max_steps):
        normal_h = tangent(basis, h @ basis)
        direction = remove_normal(gradient(basis, total, within), normal_h)
        normal_s = remove_normal(tangent(basis, s @ basis), normal_h)
        if exposure(basis, s)-floor < .001*coverage and float((direction*normal_s).sum()) < 0:
            direction = remove_normal(direction, normal_s)
        scale = float(direction.norm())
        if scale < 1e-10:
            break
        projection = basis @ basis.T
        update = direction @ basis.T / scale
        for exponent in range(10):
            trial = match_exposure(projection+(.5**exponent)*(update+update.T), h, reference)
            if exposure(trial, s) < floor:
                continue
            value = objective(trial, total, within)
            if value > score+1e-8:
                basis, score = trial, value
                steps += 1
                break
        else:
            break
    assert exposure(basis, s) >= floor
    assert abs(exposure(basis, h)/exposure(reference, h)-1) < 1e-7
    return basis, dict(logdet_start=initial, logdet_end=score, accepted_steps=steps)


def select_logdet(s, h, reference, features, labels, global_scatter, classes):
    indicators = F.one_hot(labels, classes).to(features.dtype)
    means = (indicators.T@features)/indicators.sum(0)[:, None]
    residual = features-means[labels]
    within = residual.T@residual/len(features)
    return select_from_scatter(s, h, reference, within, global_scatter/len(features))


def select_from_scatter(s, h, reference, within, between):
    ridge = .1*within.trace()/len(within)+1e-6
    within = within + ridge*torch.eye(len(within), dtype=within.dtype)
    total = within + between
    basis, diagnostic = optimize(s, h, reference, within, total)
    return basis, dict(**diagnostic, within_ridge=float(ridge))


def self_check():
    rng = torch.Generator().manual_seed(1748)
    random = torch.randn(12, 12, generator=rng, dtype=torch.float64)
    total = random.T @ random + torch.eye(12, dtype=random.dtype)
    within = torch.eye(12, dtype=random.dtype)
    basis = within[:, :4]
    direction = gradient(basis, total, within)
    step = 1e-5
    plus = torch.linalg.qr(basis+step*direction).Q
    minus = torch.linalg.qr(basis-step*direction).Q
    finite_difference = (objective(plus, total, within)-objective(minus, total, within))/(2*step)
    assert abs(finite_difference-float(direction.square().sum())) < 1e-5
    h = torch.diag(torch.arange(1, 13, dtype=random.dtype).roll(5))
    _, result = optimize(within, h, basis, within, total, max_steps=4)
    assert result['accepted_steps'] > 0 and result['logdet_end'] > result['logdet_start']


if __name__ == '__main__':
    torch.set_num_threads(4)
    self_check()
    main(extra_basis=select_logdet)
