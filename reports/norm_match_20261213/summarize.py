"""Check paired counts and compute the frozen contrasts. Python 3.10+, standard library."""
import argparse
import csv
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

from design import ARMS, EPS, contrast

HERE = Path(__file__).resolve().parent
POINTS = tuple(product((0, 1), (2, 5, 10)))
SIZES = {2: (543, 716), 5: (2498, 620), 10: (5529, 471)}
SPLIT = dict(zip(POINTS, [(1616, 522, 517), (1499, 485, 479), (1260, 400, 398),
                         (1616, 522, 517), (1502, 483, 478), (1255, 407, 396)]))
GROUPS = ('v', 'old', 'new')
PAIRS = ('n', 'hits', 'within', 'cross', 'stolen', 'start_lost', 'start_gained',
         'kept', 'fed_lost', 'fed_gained')
LEARN = ('learned', 'missing', 'rescued', 'extra_lost', 'learned_kept')
COUNTS = [f'{g}_{p}' for g in GROUPS for p in PAIRS] + list(LEARN)
INTS = set(COUNTS) | {'seed', 'stage', 'slot', 'fit', 'query', 'tracked', 'old_test',
                      'new_test', 'peak_bytes', 'train_steps', 'train_loaded', 'test_loaded'}
V_METRICS = ('v_acc', 'v_within_pct', 'v_cross_pct', 'v_stolen_pct', 'v_R',
             'v_min_R', 'v_bottom2_R', 'v_tracked_R', 'v_min_acc', 'learned_kept')
TEST_METRICS = ('old_acc', 'old_within_pct', 'old_cross_pct', 'old_stolen_pct',
                'old_retention', 'new_acc', 'new_within_pct', 'new_cross_pct',
                'new_stolen_pct', 'all_seen', 'balanced')
SCOPES = {'all': POINTS,
          **{f'seed{s}': [p for p in POINTS if p[0] == s] for s in (0, 1)},
          **{f'T{t}': [p for p in POINTS if p[1] == t] for t in (2, 5, 10)}}


def read(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for name, value in row.items():
            if name != 'arm':
                x = None if value == '' else int(value) if name in INTS else float(value)
                assert x is None or isfinite(x)
                row[name] = x
    return rows


def write(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def equal(x, y):
    assert isclose(x, y, rel_tol=1e-10, abs_tol=1e-12), (x, y)


def validate(point, rows, checks):
    index = {(r['arm'], r['slot']): r for r in rows}
    assert len(rows) == 50 and set(index) == set(product(ARMS, range(10)))
    base = [index['F_low', i] for i in range(10)]
    totals = tuple(sum(r[x] for r in base) for x in ('fit', 'query', 'v_n', 'old_n', 'new_n'))
    assert totals == SPLIT[point] + SIZES[point[1]]
    assert sum(r['tracked'] for r in base) == 1 and min(base, key=lambda r: r['q_gain'])['tracked']
    for r in rows:
        s, f = (index[a, r['slot']] for a in ('start', 'F_low'))
        for x in ('fit', 'query', 'weight', 'q_gain', 'tracked', 'learned', 'missing',
                  'v_n', 'old_n', 'new_n'):
            assert r[x] == f[x]
        equal(r['weight'], (r['fit'] + r['query']) / sum(totals[:2]))
        for group in GROUPS:
            g = group + '_'
            n, hits = r[g+'n'], r[g+'hits']
            assert n > 0 and all(0 <= r[g+x] <= n for x in PAIRS)
            assert r[g+'stolen'] == r[g+'within'] - hits <= r[g+'cross'] <= n - hits
            assert r[g+'kept'] == s[g+'hits'] - r[g+'start_lost'] == hits - r[g+'start_gained']
            assert hits - f[g+'hits'] == r[g+'fed_gained'] - r[g+'fed_lost']
            assert r[g+'fed_lost'] <= f[g+'hits'] and r[g+'fed_gained'] <= hits
            equal(r[g+'R'], s[g+'loss'] - r[g+'loss'])
        assert 0 <= r['rescued'] <= r['missing'] <= r['learned'] <= r['v_n'] - s['v_hits']
        assert 0 <= r['extra_lost'] <= r['learned'] - r['missing']
        assert r['learned_kept'] == r['learned'] - r['missing'] + r['rescued'] - r['extra_lost']
        assert r['rescued'] <= r['v_fed_gained'] and r['extra_lost'] <= r['v_fed_lost']
        assert r['learned_kept'] <= r['v_start_gained']
    by = {r['arm']: r for r in checks}
    assert len(checks) == 5 and set(by) == set(ARMS)
    for a, r in by.items():
        assert r['train_steps'] == 0 and (r['old_test'], r['new_test']) == SIZES[point[1]]
        assert r['ref_loss_max_abs'] <= 1e-7 and r['ref_scale_error'] <= 1e-6
        assert max(r[x] for x in ('norm_rel_error', 'weight_rel_error', 'max_abs_reference',
                                  'max_projector')) <= 1e-5
        equal(r['scale'], by['W_high']['norm_B'] / by['F_low']['norm_B'])
        if a == 'start':
            assert r['norm_B'] == r['norm_BA'] == 0
        else:
            assert abs(1 - r['cos_source']) <= 1e-5
            for field in ('norm_B', 'norm_BA'):
                target = by['W_high' if a.endswith('high') else 'F_low'][field]
                assert abs(1 - r[field] / target) <= 1e-5


def describe(point, rows, check, panel):
    use = [r for r in rows if panel == 'all' or r['v_n'] >= 10]
    by_r = sorted(use, key=lambda x: (x['v_R'], x['slot']))
    tracked = min(use, key=lambda x: (x['q_gain'], x['slot']))
    low, second = by_r[:2]
    tags = dict(panel=panel, seed=point[0], stage=point[1], arm=check['arm'])
    counts = {c: sum(r[c] for r in use) for c in COUNTS
              if panel == 'all' or c.startswith('v_') or c in LEARN}
    stats = dict(v_R=sum(r['weight'] * r['v_R'] for r in use) / sum(r['weight'] for r in use),
                 v_min_R=low['v_R'], v_bottom2_R=fmean(r['v_R'] for r in by_r[:2]),
                 v_tracked_R=tracked['v_R'], v_min_acc=min(100*r['v_hits']/r['v_n'] for r in use))
    for group in GROUPS if panel == 'all' else ('v',):
        g = group + '_'
        n = counts[g+'n']
        hits = counts[g+'hits']
        stats[g+'acc'] = 100 * hits / n
        for x in ('within', 'cross', 'stolen'):
            stats[g+x+'_pct'] = 100 * counts[g+x] / n
        stats[g+'vs_start'] = 100 * (counts[g+'start_gained'] - counts[g+'start_lost']) / n
        stats[g+'vs_fed'] = 100 * (counts[g+'fed_gained'] - counts[g+'fed_lost']) / n
    if panel == 'all':
        stats['old_retention'] = 100 * counts['old_kept'] / (counts['old_kept'] + counts['old_start_lost'])
        stats['all_seen'] = 100 * (counts['old_hits'] + counts['new_hits']) / (counts['old_n'] + counts['new_n'])
        stats['balanced'] = (stats['old_acc'] + stats['new_acc']) / 2
    record = dict(**tags, clients=len(use), scale=check['scale'], cos_FW=check['cos_FW'], **stats, **counts)
    worst = dict(**tags, clients=len(use), min_slot=low['slot'], min_n=low['v_n'], min_R=low['v_R'],
                 second_slot=second['slot'], second_n=second['v_n'], second_R=second['v_R'],
                 tracked_slot=tracked['slot'], tracked_n=tracked['v_n'], tracked_R=tracked['v_R'])
    return record, worst


def summarize(by_point):
    for panel, arm in product(('all', 'V10'), ARMS):
        for scope, anchors in SCOPES.items():
            lines = [by_point[panel, p, arm] for p in anchors]
            fields = [k for k in lines[0] if k not in ('panel', 'seed', 'stage', 'arm')]
            row = dict(panel=panel, scope=scope, arm=arm, points=len(lines))
            for field in fields:
                values = [r[field] for r in lines]
                if field in COUNTS or field == 'clients':
                    row['sum_'+field] = sum(values)
                else:
                    row[field] = fmean(values)
            yield row


def effects(by_point):
    simple = ('low_direction', 'high_direction', 'fed_length', 'reg_length')
    paired, overall = [], []
    for panel in ('all', 'V10'):
        for metric in V_METRICS + (TEST_METRICS if panel == 'all' else ()):
            # All effects use the sign of the reported quantity. Error rates decrease when better.
            down = metric.endswith(('_cross_pct', '_stolen_pct'))
            values = []
            for point in POINTS:
                y = {a: by_point[panel, point, a][metric] for a in ARMS}
                effect = contrast(y)
                paired.append(dict(panel=panel, metric=metric, seed=point[0], stage=point[1], **y, **effect))
                values.append(effect)
            row = dict(panel=panel, metric=metric, better='lower' if down else 'higher')
            for name in values[0]:
                series = [e[name] for e in values]
                row[name] = fmean(series)
                row[name+'_positive'] = sum(v > EPS for v in series)
                row[name+'_negative'] = sum(v < -EPS for v in series)
            for label, pair in [('direction', simple[:2]), ('length', simple[2:])]:
                col = '_negative' if down else '_positive'
                sign = -1 if down else 1
                row[label+'_supported'] = int(all(row[k]*sign > EPS and row[k+col] >= 4 for k in pair))
            overall.append(row)
    return paired, overall


def geometry(checks):
    """Geometric context only. The two directions and all four lengths are fixed."""
    for row in checks:
        if row['arm'] != 'W_high':
            continue
        s, c = row['scale'], row['cos_FW']
        assert -1 <= c <= 1
        # F has unit length in these coordinates. W_parallel = s*cos(theta) F.
        perp = (1-c*c)**0.5
        yield dict(seed=row['seed'], stage=row['stage'], scale=s, cos_FW=c,
                   W_low_along_F=c, W_low_orthogonal=perp,
                   W_high_along_F=s*c, W_high_orthogonal=s*perp,
                   W_orthogonal_energy_pct=100*(1-c*c))


def client_pairs(rows):
    """Descriptive within-position comparisons. Global accuracy still pools group counts."""
    by = {(r['seed'], r['stage'], r['slot'], r['arm']): r for r in rows}
    for (s, t), slot in product(POINTS, range(10)):
        obs = {a: by[s, t, slot, a] for a in ARMS}
        base = obs['F_low']
        for group in GROUPS + ('v_R',):
            name = group if group == 'v_R' else group+'_acc'
            n = base[group.split('_')[0]+'_n']
            y = {a: r['v_R'] if group == 'v_R' else 100*r[group+'_hits']/n for a, r in obs.items()}
            yield dict(seed=s, stage=t, slot=slot, metric=name, n=n, tracked=base['tracked'],
                       support_weight=base['weight'], **y, **contrast(y))


def analyze(clients, checks, ends):
    assert (len(clients), len(checks), len(ends)) == (300, 30, 2)
    assert {r['seed'] for r in ends} == {0, 1}
    for r in ends:
        assert r['test_loaded'] == sum(map(sum, SIZES.values())) and r['train_steps'] == 0
        assert max(r[k] for k in ('qkv_max_abs', 'history_rel', 'center_max_abs', 'scatter_rel')) <= 1e-5
    by_point, worst = {}, []
    for point in POINTS:
        matches = lambda r: (r['seed'], r['stage']) == point
        rows = list(filter(matches, clients))
        check = list(filter(matches, checks))
        validate(point, rows, check)
        for panel, a in product(('all', 'V10'), ARMS):
            bucket = [r for r in rows if r['arm'] == a]
            m, = [r for r in check if r['arm'] == a]
            r, w = describe(point, bucket, m, panel)
            by_point[panel, point, a] = r
            worst.append(w)
    contrasts, averages = effects(by_point)
    return dict(BY_POINT=list(by_point.values()), SUMMARY=list(summarize(by_point)),
                CONTRASTS=contrasts, EFFECTS=averages, WORST=worst, GEOMETRY=list(geometry(checks)),
                CLIENT_PAIRS=list(client_pairs(clients)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, help='directory containing original per-point CSVs')
    p.add_argument('--output', type=Path, default=HERE)
    args = p.parse_args()
    if args.raw:
        def gather(prefix):
            return [r for s, t in POINTS for r in read(args.raw/f'{prefix}_{s}_{t:02d}.csv')]
        inputs = dict(CLIENTS=gather('clients'), CHECK=gather('check'),
                      END=[r for seed in (0, 1) for r in read(args.raw/f'end_{seed}.csv')])
    else:
        inputs = {k: read(HERE/(k+'.csv')) for k in ('CLIENTS', 'CHECK', 'END')}
    outputs = analyze(inputs['CLIENTS'], inputs['CHECK'], inputs['END'])
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in {**(inputs if args.raw else {}), **outputs}.items():
        write(args.output/(name+'.csv'), rows)
    for v in outputs['SUMMARY']:
        if v['scope'] == v['panel'] == 'all':
            print(v['arm'], 'V, old, new, all, balanced',
                  *(round(v[k], 5) for k in ('v_acc', 'old_acc', 'new_acc', 'all_seen', 'balanced')))


if __name__ == '__main__':
    assert __debug__
    main()
