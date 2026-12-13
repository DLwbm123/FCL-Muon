"""Frozen choices. Only training-side counts enter nearest() and midpoint()."""
from statistics import fmean

EPS = 1e-9
HEADS = ('rebuilt', 'frozen')
POINTS = tuple((s, t) for s in (0, 1) for t in (2, 5, 10))
GRID = ('F1', 'F125', 'F150', 'F200', 'Fs')
OTHER = ('start', 'W', 'proj', 'flip', 'shuffle')
BASE = ('start', *GRID, 'W', 'proj', 'flip', 'shuffle')


def initial(scale):
    assert scale > 2
    return dict(zip(GRID, (1., 1.25, 1.5, 2., scale)))


def nearest(grid, hits):
    return min(grid, key=lambda k: (abs(hits[k] - hits['W']), grid[k]))


def midpoint(grid, hits):
    """An exact hit ends the search. A strict bracket is mandatory."""
    assert len(grid) <= 7
    order = sorted(grid, key=grid.get)
    y = hits['W']
    if len(order) == 7 or any(hits[k] == y for k in order):
        return None
    brackets = [(abs(hits[l]-y)+abs(hits[r]-y), grid[l], grid[r])
                for l,r in zip(order, order[1:]) if (hits[l]-y)*(hits[r]-y) < 0]
    if not brackets:
        return None
    _, left, right = min(brackets)
    return (left+right)/2


def decision(dv, old, new, overall_vs_f1, retained):
    """All arrays are W minus comparator. retained is pooled frozen-head hits."""
    assert all(len(x) == 6 for x in (dv, old, new, overall_vs_f1))
    close = sum(abs(v) <= .30+EPS for v in dv)
    mae = fmean(map(abs, dv))
    positive = sum(v > EPS for v in old)
    match = close >= 5 and mae <= .15+EPS
    benefit = fmean(old) >= .20-EPS and positive >= 4 and fmean(new) >= -.20-EPS
    general = fmean(overall_vs_f1) > EPS
    direction = retained['W'] > max(retained['flip'],retained['shuffle'])
    return dict(v_close=close, v_mae=mae, matched=int(match),
                old_delta=fmean(old), old_positive=positive, new_delta=fmean(new),
                old_new_thresholds=int(benefit), all_vs_f1=fmean(overall_vs_f1),
                overall_positive=int(general), kept_W=retained['W'], kept_flip=retained['flip'],
                kept_shuffle=retained['shuffle'], direction_pass=int(direction),
                joint=int(match and benefit and general and direction))
