"""Recompute all paired tables with the Python standard library (3.11+)."""
import csv
import math
import statistics as st
import sys
from itertools import product
from pathlib import Path

ARMS = ('rrs', 'average', 'floor')
PAIRS = (('floor', 'rrs'), ('floor', 'average'), ('average', 'rrs'))
KEYS = tuple(product((0, 1), (2, 5, 10)))
EPS = 1e-9


def number(v):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def read(path):
    with Path(path).open() as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def save(path, rows):
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def collect(source, here):
    for stem in ('clients', 'layers', 'check', 'end'):
        rows = [r for f in sorted(source.glob(stem+'_*.csv')) for r in read(f)]
        assert rows
        save(here/(stem.upper()+'.csv'), rows)


def sign(x):
    return int(x > EPS) - int(x < -EPS)


def ranks(a):
    return [1 + sum(v < x for v in a) + (a.count(x)-1)/2 for x in a]


def rho(x, y):
    if len(set(x)) <= 1 or len(set(y)) <= 1:
        return None
    return st.correlation(ranks(x), ranks(y))


def avg(v):
    values = [x for x in v if x is not None]
    return st.fmean(values) if values else None


def compare(x, y):
    marks = [sign(a)*sign(b) for a, b in zip(x, y, strict=True)]
    n = len(marks)-marks.count(0)
    return dict(same=marks.count(1), opposite=marks.count(-1), ties=marks.count(0),
                agreement=marks.count(1)/n if n else None, rho=rho(x, y))


def add(row, prefix, values):
    row.update({prefix+'_'+k: v for k, v in values.items()})


def values(rows, key):
    return [r[key] for r in rows]


def least(rows, k):
    return min(rows, key=lambda r: (r[k], r['slot']))


def weighted(rows, k):
    return sum(r[k]*r['weight'] for r in rows)/sum(values(rows, 'weight'))


def point(rows):
    ans = dict(n=len(rows), n_val=sum(values(rows, 'val')))
    for k in ('U', 'J', 'R', 'u', 'j', 'r'):
        bottom = least(rows, k)
        add(ans, k, dict(weighted=weighted(rows, k), minimum=bottom[k], slot=bottom['slot'],
                         n_val=bottom['val'], positive=sum(sign(v)>0 for v in values(rows, k)),
                         negative=sum(sign(v)<0 for v in values(rows, k))))
    for k in ('U', 'u'):
        weakest = least(rows, k)
        for target in (('J', 'R') if k == 'U' else ('j', 'r')):
            ordered = sorted(rows, key=lambda r: (r[target], r['slot']))
            m = compare(values(rows, k), values(rows, target))
            m.update(predicted_worst_rank=ordered.index(weakest)+1,
                     predicted_worst_observed=weakest[target],
                     actual_worst_prediction=ordered[0][k])
            add(ans, k+target, m)
    for k in ('before', 'virtual', 'round'):
        for field in ('hits', 'new_to_old', 'within'):
            name = k+'_'+field
            ans[name] = sum(values(rows, name))
            ans[name+'_pct'] = 100*ans[name]/ans['n_val']
    for k in ('capacity', 'own', 'energy_rrs', 'energy_pool'):
        ans[k+'_mean'] = avg(values(rows, k))
    ans['rho_energy_rrs_r'] = rho(values(rows, 'energy_rrs'), values(rows, 'r'))
    ans['rho_capacity_r'] = rho(values(rows, 'capacity'), values(rows, 'r'))
    return ans


def contrast(rows, base, treated):
    ans = dict(n=len(rows))
    for k in ('U', 'J', 'R', 'u', 'j', 'r'):
        add(ans, k, dict(weighted=weighted(rows, k),
                         minimum=least(treated, k)[k]-least(base, k)[k],
                         positive=sum(sign(x)>0 for x in values(rows, k)),
                         negative=sum(sign(x)<0 for x in values(rows, k))))
    for k, comparator in (('base_u', base), ('new_u', treated), ('base_U', base),
                          ('base_R', base), ('base_r', base), ('new_R', treated), ('new_r', treated)):
        who = least(comparator, k.split('_')[1])['slot']
        match = next(r for r in rows if r['slot'] == who)
        add(ans, k, {v: match[v] for v in ('slot', 'val', 'U', 'J', 'R', 'u', 'j', 'r')})
    for pair in ('UJ', 'UR', 'JR', 'uj', 'ur', 'jr'):
        add(ans, pair, compare(*[values(rows, k) for k in pair]))
    for k in ('hits', 'within', 'new_to_old'):
        ans[k+'_pp'] = 100*sum(values(rows, k))/sum(values(rows, 'val'))
    return ans


def aggregate(points, changes):
    out = dict(anchors=len(points), clients=len(changes))
    for k in ('U_weighted', 'J_weighted', 'R_weighted', 'U_minimum', 'J_minimum', 'R_minimum',
              'u_minimum', 'j_minimum', 'r_minimum', 'base_u_U', 'base_u_J', 'base_u_R',
              'base_u_r', 'new_u_R', 'base_U_R', 'base_R_R', 'base_r_R',
              'hits_pp', 'within_pp', 'new_to_old_pp'):
        a = values(points, k)
        add(out, k, dict(mean=avg(a), median=st.median(a), up=sum(sign(x)>0 for x in a),
                         down=sum(sign(x)<0 for x in a)))
    for pair in ('UJ', 'UR', 'JR', 'uj', 'ur', 'jr'):
        change = compare(*[values(changes, k) for k in pair])
        change['mean_rho'] = avg(values(points, pair+'_rho'))
        add(out, pair, change)
    out['R_up'] = sum(sign(v)>0 for v in values(changes, 'R'))
    out['R_down'] = sum(sign(v)<0 for v in values(changes, 'R'))
    out['pass'] = int(len(points)==6 and out['r_minimum_up'] >= 4 and out['base_u_R_up'] >= 4
                      and (out['UR_agreement'] or 0.) > .5 and sign(out['R_weighted_mean']) >= 0)
    return out


def screen(raw, minimum, keys=KEYS):
    by, points, changes, overview = [], [], [], []
    for seed, t in keys:
        group = dict(seed=seed, stage=t, min_val=minimum)
        arms = {}
        for arm in ARMS:
            x = sorted((r for r in raw if (r['seed'], r['stage'], r['arm']) == (seed, t, arm)
                        and r['val'] >= minimum), key=lambda r: r['slot'])
            assert x and all(r['B'] > 0 for r in x)
            for row in x:
                row.update(capacity=row['C']/row['B'], own=row['L']/row['B'])
                row.update({k.lower(): row[k]/row['B'] for k in ('U', 'J', 'R')})
            arms[arm] = x
            by.append(dict(**group, arm=arm, **point(x)))
        for new, old in PAIRS:
            key = dict(**group, treatment=new, control=old)
            paired = []
            for a, b in zip(arms[new], arms[old], strict=True):
                for k in ('slot','val','weight','fit','query','B','steps','before_loss','before_hits'):
                    assert a[k] == b[k], (key, k)
                row = dict(**key, slot=a['slot'], val=a['val'], weight=a['weight'])
                row.update({k: a[k]-b[k] for k in ('U','J','R','u','j','r')})
                row.update({k: a['round_'+k]-b['round_'+k] for k in ('hits','within','new_to_old')})
                paired.append(row)
            points.append(dict(**key, **contrast(paired, arms[old], arms[new])))
            changes.extend(paired)
    for new, old in PAIRS:
        def part(items):
            return [r for r in items if (r['treatment'], r['control']) == (new, old)]
        overview.append(dict(min_val=minimum, treatment=new, control=old,
                             **aggregate(part(points), part(changes))))
    return by, points, changes, overview


def weakest(raw, minimum, keys=KEYS):
    """Short shareable table with the identity and actual gain of each tail client."""
    rows = []
    for seed, t in keys:
        pool = [r for r in raw if (r['seed'], r['stage']) == (seed, t) and r['val'] >= minimum]
        ref = least([r for r in pool if r['arm']=='rrs'], 'u')['slot']
        for arm in ARMS:
            members = [r for r in pool if r['arm'] == arm]
            forecast, actual, relative = [least(members, k) for k in ('u','R','r')]
            match = next(r for r in members if r['slot']==ref)
            rows.append(dict(seed=seed, stage=t, min_val=minimum, arm=arm,
                predicted_slot=forecast['slot'], predicted_n=forecast['val'],
                predicted_min_u=forecast['u'], observed_R_here=forecast['R'],
                observed_r_rank=sorted(members, key=lambda r: (r['r'], r['slot'])).index(forecast)+1,
                actual_slot=actual['slot'], actual_n=actual['val'], actual_min_R=actual['R'],
                relative_slot=relative['slot'], relative_B=relative['B'], actual_min_r=relative['r'],
                rrs_predicted_slot=ref, fixed_U=match['U'], fixed_J=match['J'], fixed_R=match['R'],
                weighted_R=weighted(members, 'R')))
    return rows


def verify(raw, checks, layers, end):
    assert len(raw)==180 and len(checks)==18 and len(layers)==216 and len(end)==2
    assert {e['seed'] for e in end} == {0, 1}
    assert all(not r['test_loaded'] and max(r[k] for k in ('qkv_max_abs','history_rel',
               'center_max_abs','scatter_rel')) <= 1e-5 for r in end)
    for seed, t in KEYS:
        for arm in ARMS:
            def take(items):
                return [r for r in items if (r['seed'],r['stage'],r['arm'])==(seed,t,arm)]
            check, = take(checks)
            assert not check['test_images'] and check['risk_ratio'] <= 1+1e-5
            assert max(check['max_abs_reference'], check['max_projector'], check['max_orthogonality']) <= 1e-5
            assert check['max_h'] <= 1+1e-5 and check['min_s'] >= .99-1e-5
            z = take(layers)
            assert sorted(values(z, 'layer')) == list(range(12))
            assert sum(r['pick'] != 0 for r in z) == check['changed']
            obs = take(raw)
            assert sorted(values(obs, 'slot')) == list(range(10))
            assert sum(values(obs, 'steps')) == check['n']
            assert abs(sum(values(obs, 'weight'))-1) < 1e-10
            n = sum(r['fit']+r['query'] for r in obs)
            for r in obs:
                assert all(math.isfinite(v) for v in r.values() if isinstance(v, float))
                assert r['visits'] == 5*(r['fit']+r['query']) and abs(r['weight'] - r['visits']/(5*n)) < 1e-10
                assert abs(r['J']-(r['before_loss']-r['virtual_loss'])) < 1e-10
                assert abs(r['R']-(r['before_loss']-r['round_loss'])) < 1e-10
                assert max(abs(r['U']), abs(r['L'])) <= r['C']+1e-8 <= r['B']+2e-8
                assert 0 <= r['round_hits'] <= r['round_within'] <= r['val']
                assert r['round_hits']+r['round_new_to_old'] <= r['val']


def main():
    here = Path(__file__).resolve().parent
    if len(sys.argv)==2:
        collect(Path(sys.argv[1]), here)
    raw, checks, layers, end = [read(here/f'{name}.csv') for name in ('CLIENTS','CHECK','LAYERS','END')]
    verify(raw, checks, layers, end)
    primary, sensitivity = screen(raw, 1), screen(raw, 10)
    save(here/'WORST.csv', weakest(raw, 1)+weakest(raw, 10))
    for name, a, b in zip(('BY_POINT','PAIRS','CHANGES','SCREEN'), primary, sensitivity):
        save(here/f'{name}.csv', a+b)
    for r in primary[-1]:
        print(r['treatment'], r['control'], r['r_minimum_up'], r['base_u_R_up'],
              r['UR_agreement'], r['R_weighted_mean'], r['pass'])


if __name__ == '__main__':
    main()
