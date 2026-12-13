"""Separate retrospective comparison of already logged readouts. No new forward."""
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys


def readout(seed, root):
    stages = json.loads((root/'metrics.json').read_text())['stages']
    assert len(stages) == 10
    for t, stage in enumerate(stages, 1):
        assert stage['task'] == t - 1
        for method in ('identity', 'translation', 'mean_only', 'full'):
            record = stage['branch_readouts'][method]
            cm = record['confusion']
            assert len(cm) == 20*t and all(len(row) == 20*t for row in cm)
            sizes = [sum(row) for row in cm]
            hit = [row[i] for i, row in enumerate(cm)]
            assert math.isclose(sum(hit) / sum(sizes), record['all_seen'])
            yield dict(seed=seed, stage=t, readout=method, samples=sum(sizes), hits=sum(hit),
                       old_n=sum(sizes[:-20]), old_hits=sum(hit[:-20]),
                       new_n=sum(sizes[-20:]), new_hits=sum(hit[-20:]))


def extract():
    rows = [r for s in range(3) for r in readout(s, Path(os.environ[f'PATH{s+2}']))]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


def read(filename):
    with (Path(__file__).resolve().parent / filename).open() as f:
        return list(csv.DictReader(f))


def compare():
    past = read('ARCHIVE_READOUTS.csv')
    assert len(past) == 120
    anchor = {(r['branch'], r['stage']): r for r in
              read('../spectral_readout_20261212/ARCHIVE_DIAGNOSTICS.csv') if r['arm'] == 'equal'}
    main = [r for r in read('../spectral_readout_20261212/PER_STAGE.csv')
            if r['head'] == 'lda' and r['dataset'] == 'ir' and r['arm'] == 'equal']
    control = {(r['seed'], r['stage']): r for r in main}
    assert len(control) == 30
    for r in past:
        base = control[r['seed'], r['stage']]
        assert all(base[f] == r[f] for f in ('samples', 'old_n', 'new_n'))
        if r['stage'] == '1':
            assert r['hits'] == base['hits']
        if r['seed'] == '0':
            other = anchor[r['readout'], r['stage']]
            assert all(r[f] == other[f] for f in ('samples', 'hits', 'old_n'))
    heads = {m: [r for r in past if r['readout'] == m] for m in ('identity','translation','mean_only','full')}
    heads['oat64'] = main
    for method, rows in heads.items():
        assert {(r['seed'], r['stage']) for r in rows} == set(control) and len(rows) == 30
        def avg(h='hits', n='samples', start=1, seed=None):
            return mean(100*int(r[h])/int(r[n]) for r in rows if int(r['stage']) >= start
                        and (seed is None or int(r['seed']) == seed))
        print(method, 'T1-10', *(round(avg(seed=s), 6) for s in [0, 1, 2, None]),
              'T2-10', round(avg(start=2), 6), 'T10', round(avg(start=10), 6),
              'old/new', round(avg('old_hits','old_n',2), 6), round(avg('new_hits','new_n',2), 6))


if __name__ == '__main__':
    if os.environ.get('EXTRACT') == '1':
        extract()
    else:
        compare()
