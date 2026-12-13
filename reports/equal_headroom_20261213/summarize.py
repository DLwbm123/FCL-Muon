"""Reproduce the published summaries from aggregate counts. Python 3.10+, no GPU."""
import csv
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
KEY = ('dataset', 'seed', 'arm', 'condition')
MODES = ('actual', 'center', 'scatter', 'joint', 'one_step', 'common', 'cohort')
COUNTS = ('samples', 'hits', 'old_n', 'old_hits', 'new_n', 'new_hits',
          'old_within_hits', 'old_to_new', 'new_to_old', 'new_within_hits',
          'old_gain', 'new_gain', 'old_loss', 'new_loss')
METRICS = {'all': ('hits', 'samples'), 'old': ('old_hits', 'old_n'), 'new': ('new_hits', 'new_n'),
           'old_within': ('old_within_hits', 'old_n'), 'new_within': ('new_within_hits', 'new_n'),
           'old_to_new': ('old_to_new', 'old_n'), 'new_to_old': ('new_to_old', 'new_n'),
           'old_contrib': ('old_hits', 'samples'), 'new_contrib': ('new_hits', 'samples')}
LANES = (2, 3, 4, 8, 9, 6, 5)
WINDOWS = {'T1-10': range(1, 11), 'T2-10': range(2, 11), 'T2-4': range(2, 5),
           'T5-10': range(5, 11), 'T10': [10]}


def read(path):
    with Path(path).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with (ROOT / path).open('w', encoding='utf8', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def collect(source):
    for prefix, target, length in [('counts', 'PER_STAGE', 70), ('errors', 'DIAGNOSTICS', 9),
                                   ('verified', 'CHECKS', 1)]:
        rows = []
        for i in LANES:
            packet = read(source / f'{prefix}_{i}.csv')
            assert len(packet) == length
            rows.extend(packet)
        write(target + '.csv', rows)


def key(r):
    return tuple(r[k] for k in KEY)


def reference():
    control = {}
    for r in read(ROOT.parent / 'spectral_readout_20261212/PER_STAGE.csv'):
        if r['head'] == 'lda':
            control[(r['dataset'], r['seed'], r['arm'], 'default'), int(r['stage'])] = r
    for r in read(ROOT.parent / 'late_pairs_20261212/PER_STAGE.csv'):
        if r['condition'] in ('alpha', 'partial'):
            control[('ir', r['seed'], r['arm'], r['condition']), int(r['stage'])] = r
    return control


def parse():
    ref = reference()
    tables = {}
    for r in read(ROOT/'PER_STAGE.csv'):
        k = key(r)
        t = int(r['stage'])
        cell = r['cell']
        table = tables.setdefault(k, {})
        c = {f: int(r[f]) for f in COUNTS}
        assert (cell, t) not in table and cell in MODES
        assert c['samples'] == c['old_n'] + c['new_n'] and c['hits'] == c['old_hits'] + c['new_hits']
        if cell == 'actual':
            linked = ref[k, t]
            assert all(c[f] == int(linked[f]) for f in COUNTS if f in linked and f not in COUNTS[-4:]), (k, t)
        table[cell, t] = c
    checks = read(ROOT/'CHECKS.csv')
    assert len(tables) == len(checks) == 7 and set(tables) == {key(v) for v in checks}
    assert all(float(r['qkv_max_abs']) == 0 and int(r['checked_stages']) == 10 for r in checks)
    assert sum(int(r['prior_endpoint_cells']) for r in checks) == 4
    for k, table in tables.items():
        assert len(table) == 70
        for (cell, t), r in table.items():
            base = table['actual', t]
            assert 1 <= t <= 10
            if t == 1 or (t == 2 and cell == 'one_step'):
                assert r == base
            for g in ('old', 'new'):
                assert r[g+'_n'] == base[g+'_n']
                assert r[g+'_hits'] - base[g+'_hits'] == r[g+'_gain'] - r[g+'_loss']
                assert r[g+'_hits'] <= r[g+'_within_hits'] <= r[g+'_n']
    return tables


def rate(r, m):
    h, n = METRICS[m]
    return 100 * int(r[h]) / int(r[n])


def average(table, cell, stages, metric):
    defined = stages if metric == 'all' else [t for t in stages if t >= 2]
    return mean(rate(table[cell, t], metric) for t in defined)


def stat(rows, fields):
    return {f: mean(float(row[f]) for row in rows) for f in fields}


def primary(k):
    return k[0] == 'ir' and k[2:] == ('equal', 'default')


def combine(rows, groups, metrics):
    # All between-seed summaries use equal weight per seed.
    meta = dict(dataset='ir', seed='mean', arm='equal', condition='default')
    pooled = []
    for group in dict.fromkeys(tuple(r[g] for g in groups) for r in rows):
        part = [r for r in rows if primary(key(r)) and tuple(r[g] for g in groups) == group]
        assert sorted(r['seed'] for r in part) == ['0', '1', '2']
        pooled.append(dict(**meta, **dict(zip(groups, group)), **stat(part, metrics)))
    return pooled


def main():
    if len(sys.argv) == 2:
        collect(Path(sys.argv[1]))
    tables = parse()
    rollup, curves, diagnostic = [], [], []
    ref = reference()
    raw = read(ROOT / 'DIAGNOSTICS.csv')
    assert len(raw) == 63
    fields = [f for f in raw[0] if f not in (*KEY, 'stage')]
    for k, table in tables.items():
        meta = dict(zip(KEY, k))
        selected = [r for r in raw if key(r) == k]
        assert sorted(int(r['stage']) for r in selected) == list(range(2, 11))
        for r in selected:
            assert abs(sum(float(r[f+'_energy']) for f in ('common', 'between', 'within')) - 1) < 1e-9
            assert 0 < int(r['contrast_rank']) < int(r['clients'])
        for name, stages in WINDOWS.items():
            if name != 'T1-10':
                diagnostic.append(dict(**meta, window=name,
                    **stat([r for r in selected if int(r['stage']) in stages], fields)))
            for mode in MODES:
                rates = {m: average(table, mode, stages, m) for m in METRICS}
                delta = {m+'_pp': val - average(table, 'actual', stages, m) for m, val in rates.items()}
                if name == 'T1-10':
                    # The other stagewise metrics start at T2. Keep only AIA for T1-10.
                    rates = {m: val if m == 'all' else '' for m, val in rates.items()}
                    delta = {m: val if m == 'all_pp' else '' for m, val in delta.items()}
                else:
                    assert abs(delta['all_pp'] - delta['old_contrib_pp'] - delta['new_contrib_pp']) < 1e-9
                rollup.append(dict(**meta, window=name, cell=mode,
                                   **{m+'_pct': v for m, v in rates.items()}, **delta))
        for t in range(1, 11):
            by = {m: rate(table[m, t], 'all') for m in MODES}
            gap = {m+'_pp': by[m] - by['actual'] for m in MODES[1:]}
            adamw = rate(ref[(k[0], k[1], 'adamw', k[3]), t], 'all')
            curves.append(dict(**meta, stage=t, actual_pct=by['actual'], joint_pct=by['joint'], **gap,
                               current_given_reset_pp=by['joint'] - by['one_step'],
                               scatter_after_center_pp=by['joint'] - by['center'],
                               interaction_pp=gap['joint_pp'] - gap['center_pp'] - gap['scatter_pp'],
                               actual_minus_adamw_pp=by['actual'] - adamw))
    pooled = combine(curves, ['stage'], list(curves[0])[5:])
    write('CURVES.csv', curves + pooled)
    write('ERROR_SUMMARY.csv', diagnostic + combine(diagnostic, ['window'], fields))
    summary = []
    for window in WINDOWS:
        for mode in MODES:
            part = [r for r in rollup if primary(key(r)) and r['window'] == window and r['cell'] == mode]
            assert len(part) == 3
            values = {f: mean(v[f] for v in part) if part[0][f] != '' else '' for f in list(part[0])[6:]}
            summary.append(dict(dataset='ir', seed='mean', arm='equal', condition='default',
                                window=window, cell=mode, **values))
    write('SUMMARY.csv', rollup + summary)
    for name, stages in WINDOWS.items():
        paired = [r['all_pp'] for r in rollup if r['window'] == name and primary(key(r)) and r['cell'] == 'joint']
        base = mean(r['actual_minus_adamw_pp'] for r in pooled if r['stage'] in stages)
        print(name, 'joint - actual:', *(round(x, 5) for x in paired),
              'mean / sample SD', round(mean(paired), 5), round(stdev(paired), 5),
              'actual - AdamW', round(base, 5))


if __name__ == '__main__':
    main()
