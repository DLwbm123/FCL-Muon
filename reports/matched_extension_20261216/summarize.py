"""Recompute the pre-registered within-seed contrasts with exact count ratios."""
import csv
import itertools
import os
from fractions import Fraction as F
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SYNC = ROOT.parent / 'sync_compatibility_20261215'
REPEAT = ROOT.parent / 'rrs_spectrum_replication_20261207'
SCALED = ROOT.parent / 'plasticity_aggregation_20261208'
ARMS = ('half', 'three_quarters', 'adamw', 'equal')
STAGES = tuple(range(2, 11))
FIELDS = ('samples', 'hits', 'old_n', 'old_hits', 'new_n', 'new_hits', 'old_within_hits',
          'old_to_new', 'new_to_old', 'new_within_hits')
RATES = ('all_seen', 'old', 'new', 'old_within', 'new_within', 'old_to_new', 'new_to_old',
         'old_contribution', 'new_contribution', 'old_lost', 'new_lost')


def read(p):
    with p.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def save(file, rows):
    if not rows:
        raise ValueError(f'empty table {file}')
    with (ROOT / file).open('w', encoding='utf8', newline='') as f:
        columns = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: float(v) if isinstance(v, F) else v for k, v in r.items()})


def index(rows, keys=('seed', 'arm', 'stage')):
    idx = {}
    for r in rows:
        key = tuple(int(r[k]) if k in ('stage', 'seed') else r[k] for k in keys)
        if key in idx:
            raise ValueError(f'duplicate {key}')
        idx[key] = r
    return idx


def archive():
    prior = index([r for r in read(SYNC / 'PER_STAGE.csv')
                   if (r['dataset'], r['basis'], r['cell']) == ('ir', 'rrs', 'actual')])
    assert len(prior) == 80
    for rec in read(SCALED / 'PER_STAGE.csv') + read(REPEAT / 'PER_STAGE.csv'):
        if rec.get('basis', 'rrs') != 'rrs':
            continue
        key = int(rec.get('seed', 2)), rec['arm'], int(rec['stage'])
        assert all(int(prior[key][k]) == int(rec[k]) for k in FIELDS[:-1]), key
    return prior


def counts(row):
    d = {k: int(row[k]) for k in FIELDS}
    assert d['samples'] == d['old_n'] + d['new_n']
    assert d['hits'] == d['old_hits'] + d['new_hits']
    for side, other in [('old', 'new'), ('new', 'old')]:
        hit, n = d[side + '_hits'], d[side + '_n']
        within, cross = d[side + '_within_hits'], d[side + '_to_' + other]
        assert 0 <= hit <= within <= n and within - hit <= cross <= n - hit
    return d


def pct(n, d):
    return F(100*n, d) if d else None


def rates(d):
    a, b, n = d['old_n'], d['new_n'], d['samples']
    return dict(all_seen=pct(d['hits'], n), old=pct(d['old_hits'], a), new=pct(d['new_hits'], b),
                old_within=pct(d['old_within_hits'], a), new_within=pct(d['new_within_hits'], b),
                old_to_new=pct(d['old_to_new'], a), new_to_old=pct(d['new_to_old'], b),
                old_contribution=pct(d['old_hits'], n), new_contribution=pct(d['new_hits'], n),
                old_lost=pct(d['old_within_hits']-d['old_hits'], a),
                new_lost=pct(d['new_within_hits']-d['new_hits'], b))


def average(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0]}


def delta(a, b):
    return {k: a[k] - b[k] for k in a}


def mix(a, b, w):
    return {k: (1-w)*a[k] + w*b[k] for k in a}


def summarize(x, seed, arm, stages=STAGES):
    r = average([x[seed, arm, t] for t in stages])
    if tuple(stages) == STAGES:
        r.update(aia10=mean(x[seed, arm, t]['all_seen'] for t in range(1, 11)),
                 last=x[seed, arm, 10]['all_seen'], last_old=x[seed, arm, 10]['old'],
                 last_new=x[seed, arm, 10]['new'])
    assert r['all_seen'] == r['old_contribution'] + r['new_contribution']
    return r


def candidates(pts, relaxed=False):
    """Adjacent equality or old-accuracy envelope at new >= target on all line segments."""
    y = pts['equal']['new']
    ordinary = ARMS[:-1]
    pairs = itertools.combinations(ordinary, 2) if relaxed else zip(ordinary, ordinary[1:])
    # Report every matching observed point once, also in a flat segment.
    for arm in ordinary:
        if pts[arm]['new'] == y or (relaxed and pts[arm]['new'] >= y):
            yield arm, arm, F(0), pts[arm]
    for left, right in pairs:
        a, b = pts[left], pts[right]
        if (a['new'] - y) * (b['new'] - y) < 0:
            w = (y - a['new']) / (b['new'] - a['new'])
            assert 0 < w < 1
            yield left, right, w, mix(a, b, w)


def match(pts, seed, stage, relaxed=False):
    info = dict(seed=seed, stage=stage, rule='envelope' if relaxed else 'adjacent',
                equal_new=pts['equal']['new'], equal_old=pts['equal']['old'],
                low_new=min(pts[a]['new'] for a in ARMS[:-1]),
                high_new=max(pts[a]['new'] for a in ARMS[:-1]))
    options = list(candidates(pts, relaxed))
    if not options:
        return [dict(**info, covered=0, selected=0)]
    # Most demanding old-class reference. An exact tie is resolved in emission order.
    best = max(range(len(options)), key=lambda i: options[i][-1]['old'])
    result = []
    for i, (left, right, w, est) in enumerate(options):
        diff = delta(pts['equal'], est)
        assert diff['new'] <= 0 if relaxed else diff['new'] == 0
        result.append(dict(**info, covered=1, selected=int(i == best), left=left, right=right,
                           right_weight=w, observed=int(left == right), ref_old=est['old'],
                           ref_new=est['new'], **{'d_' + k: v for k, v in diff.items()}))
    return result


def reproduce_seed2(pts, rows):
    row = next(x for x in rows if x['selected'] == 1 and x['rule'] == 'adjacent')
    old = next(x for x in read(SYNC / 'STEP_MATCH.csv')
               if x['cell'] == 'actual' and x['arm'] == 'difference')
    for f in (*RATES[:-2], 'aia10', 'last'):
        assert abs(float(row['d_' + f]) - float(old['aia2' if f == 'all_seen' else f])) < 1e-10
    assert abs(float(row['right_weight']) - float(old['high_weight'])) < 1e-10
    assert (row['left'], row['right']) == ARMS[:2]
    return row


def choose(matches):
    paired = {r['seed']: r for r in matches if r['selected'] and r['rule'] == 'adjacent'}
    gate = []
    for name, seeds in [('new_only', (0, 1)), ('all', (0, 1, 2))]:
        available = [paired[s] for s in seeds if s in paired]
        info = dict(cohort=name, seeds=len(seeds), matched=len(available),
                    old_positive=sum(x['d_old'] > 0 for x in available))
        if len(available) == len(seeds):
            d = average([{k: v for k, v in x.items() if k.startswith('d_')} for x in available])
            info.update(d)
            if name == 'all':
                ok = info['old_positive'] == 3 and d['d_old'] >= F(1, 5) and d['d_all_seen'] > 0
                info['decision'] = 'GO' if ok else 'STOP'
        elif name == 'all':
            info['decision'] = 'NO_COVERAGE'
        gate.append(info)
    return gate


def analyze(data, seeds):
    assert set(data) == set(itertools.product(seeds, ARMS, range(1, 11)))
    raw = {key: counts(row) for key, row in data.items()}
    x = {key: rates(v) for key, v in raw.items()}
    stages, runs, pairs, details, points, robust, pieces = [], [], [], [], [], [], []
    for s in seeds:
        seen = 0
        for t in range(1, 11):
            baseline = raw[s, 'adamw', t]
            assert baseline['old_n'] == seen
            seen = baseline['samples']
            for arm in ARMS:
                k = s, arm, t
                assert all(raw[k][j] == baseline[j] for j in ('samples', 'old_n', 'new_n'))
                assert t > 1 or raw[k] == baseline
                stages.append(dict(seed=s, arm=arm, stage=t, **raw[k], **{u+'_pct': v for u, v in x[k].items()}))
            if t == 1:
                continue
            pts = {a: x[s, a, t] for a in ARMS}
            for rule in (False, True):
                details.extend(match(pts, s, t, rule))
            for a in ARMS[:-1]:
                d = delta(pts['equal'], pts[a])
                points.append(dict(seed=s, stage=t, reference=a,
                                   old_and_new_ge=int(d['new'] >= 0 and d['old'] >= 0),
                                   old_and_new_gt=int(d['new'] > 0 and d['old'] > 0), **d))
        assert seen == 6000
        pts = {a: summarize(x, s, a) for a in ARMS}
        runs.extend(dict(seed=s, arm=a, **pts[a]) for a in ARMS)
        for rule in (False, True):
            pairs.extend(match(pts, s, 'T2-T10', rule))
        for a in ARMS[:-1]:
            for name, ts in (('T2-T4', (2, 3, 4)), ('T5-T10', range(5, 11)), ('T2-T10', STAGES)):
                pieces.append(dict(seed=s, reference=a, segment=name,
                                   **delta(summarize(x, s, 'equal', ts), summarize(x, s, a, ts))))
        for rule in ('adjacent', 'envelope'):
            sel = [r for r in details if r['seed'] == s and r['rule'] == rule and r['selected']]
            robust.append(dict(seed=s, rule=rule, covered=len(sel), observed=sum(r['observed'] for r in sel),
                               old_positive=sum(r['d_old'] > 0 for r in sel),
                               mean_d_old=mean(r['d_old'] for r in sel) if sel else None,
                               mean_d_aia=mean(r['d_all_seen'] for r in sel) if sel else None))
        if s == 2:
            check = reproduce_seed2(pts, [r for r in pairs if r['seed'] == 2])
            print('Seed 2 verified, old gap', float(check['d_old']))
    return stages, runs, pairs, details, points, robust, pieces


def main():
    data = archive()
    if os.environ.get('VERIFY_ARCHIVE_ONLY') == '1':
        z = analyze({k: v for k, v in data.items() if k[0] == 2}, (2,))
        for r in z[5]:
            print(r['rule'], r['covered'], r['observed'], r['old_positive'], float(r['mean_d_old']))
        return
    new = index(read(ROOT/'TRAINING.csv'))
    assert set(new) == set(itertools.product([0, 1], ARMS[:2], range(1, 11)))
    assert not set(new).intersection(data)
    data.update(new)
    tables = analyze(data, (0, 1, 2))
    for stem, table in zip(('PER_STAGE', 'SUMMARY', 'MATCH', 'MATCH_STAGE', 'DIRECT', 'SUPPORT', 'SEGMENTS'),
                           tables, strict=True):
        save(stem + '.csv', table)
    gate = choose(tables[2])
    save('GATE.csv', gate)
    print(gate[-1]['decision'])


if __name__ == '__main__':
    main()
