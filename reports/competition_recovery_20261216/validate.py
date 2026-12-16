"""Check discontinuities, tied gaps, negative offsets and zero-loss solutions by enumeration."""
from itertools import product
from math import inf, nextafter
from sweep import scan


def brute(gaps, old, new):
    ds = [-inf, 0.0, inf] + [d for v in gaps for d in (v, nextafter(v, inf))]
    scores = [(sum(o and x >= d for o, x in zip(old, gaps)), sum(n and x < d for n, x in zip(new, gaps)))
              for d in ds]
    best = {k: max(n for q, n in scores if q == k) for k in {q for q, n in scores}}
    row, spans = scan(gaps, old, new)
    assert {q: n for a,b,n in spans for q in range(a, b+1)} == best
    assert scores[1] == (row["zero_old"], row["zero_new"])
    assert best[row["zero_old"]] == row["protected_new"]
    assert all(x >= row["delta"] for x,o in zip(gaps,old) if o and x >= 0)


if __name__ == "__main__":
    kinds = [0, 1, 2]  # neither internally correct, old correct, new correct
    for v in product([-1.0, 0.0, 0.125, 1.0], repeat=4):
        for group in product(kinds, repeat=4):
            brute(list(v), [a == 1 for a in group], [a == 2 for a in group])
    print("Verified 20736 small cases")
