"""Exact grouping of score gaps. Uses no labels for the threshold decision."""
from bisect import bisect_left
from collections import Counter
from math import isfinite, nextafter, inf


def compress(best):
    """Encode a step function on attainable integer counts, without bridging holes."""
    spans = []
    for q in sorted(best):
        if spans and spans[-1][1]+1 == q and spans[-1][2] == best[q]:
            spans[-1][1] = q
        else:
            spans.append([q, q, best[q]])
    return spans


def scan(gaps, old_ok, new_ok):
    """A tie votes old. Only group-internal correct cases can change a hit count."""
    assert len(gaps) == len(old_ok) == len(new_ok)
    assert all(isfinite(x) for x in gaps)
    assert not any(a and b for a, b in zip(old_ok, new_ok))
    old = sorted(x for x, ok in zip(gaps, old_ok) if ok)
    new = sorted(x for x, ok in zip(gaps, new_ok) if ok)
    og, ng = Counter(old), Counter(new)
    o, n = len(old), 0
    best = {o: n}
    for gap in sorted(og.keys() | ng.keys()):
        o -= og[gap]
        n += ng[gap]
        best[o] = n
    assert o == 0 and n == len(new)
    # Independent check of every attainable target. Count all new gaps strictly
    # below the largest admissible threshold, never break a tied block.
    for q, hits in best.items():
        threshold = old[len(old)-q] if q else inf
        assert len(old)-bisect_left(old, threshold) == q
        assert bisect_left(new, threshold) == hits
    oi, ni = bisect_left(old, 0), bisect_left(new, 0)
    base_old = len(old)-oi
    optimum = best[base_old]
    delta = 0.0
    if optimum > ni:
        delta = old[oi] if base_old else nextafter(new[-1], inf)
    assert delta >= 0 and isfinite(delta)
    assert bisect_left(old, delta) == oi and bisect_left(new, delta) == optimum
    assert all(g >= delta for g, ok in zip(gaps, old_ok) if ok and g >= 0)
    spans = compress(best)
    assert all(a <= b for a,b,_ in spans)
    assert all(v >= w and b < c for (_, b, v), (c, _, w) in zip(spans, spans[1:]))
    detail = dict(zero_old=base_old, zero_new=ni, protected_new=optimum,
                  recovered=optimum-ni, eligible=len(new)-ni, delta=delta,
                  old_ceiling=len(old), new_ceiling=len(new), reachable=len(best),
                  holes=len(old)+1-len(best), ties=len(gaps)-len(set(gaps)),
                  cross_ties=len(og.keys() & ng.keys()), zero_ties=gaps.count(0.0))
    return detail, spans
