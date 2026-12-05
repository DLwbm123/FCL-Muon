"""Check the archived readouts and decompose the paired offline gain."""

import csv
import json
from pathlib import Path
from statistics import mean
import sys


ARMS = ('rrs', 'solver_only', 'pooled')
CONTRASTS = (('pooled', 'rrs'), ('solver_only', 'rrs'), ('pooled', 'solver_only'))


def summarize(rows, metric):
    scale = 100 if metric == 'balanced_acc' else 1
    result = {arm: scale*mean(r[f'{metric}_{arm}'] for r in rows) for arm in ARMS}
    for a, b in CONTRASTS:
        differences = [scale*(r[f'{metric}_{a}']-r[f'{metric}_{b}']) for r in rows]
        result[f'{a}_minus_{b}'] = dict(mean=mean(differences),
                                        wins=sum(d>1e-12 for d in differences),
                                        ties=sum(abs(d)<=1e-12 for d in differences),
                                        losses=sum(d < -1e-12 for d in differences))
    return result


def main():
    receipts, archive, out = map(Path, sys.argv[1:])
    metric_keys = ('balanced_acc', 'macro_margin')
    raw = [json.loads(line) for line in receipts.read_text().splitlines()]
    expected = {(s, t) for s in (0, 1) for t in range(1, 11)}
    assert len(raw) == len(expected) and {(r['seed'], r['stage']) for r in raw} == expected
    with archive.open() as stream:
        archived = {(int(row['seed']), int(row['stage']), int(row['layer'])):row
                    for row in csv.DictReader(stream)}
    assert len(archived) == 24
    measured = []
    parity = {f'{metric}_{arm}':0. for metric in metric_keys for arm in ('rrs', 'pooled', 'adjusted')}
    for receipt in raw:
        seed, stage = receipt['seed'], receipt['stage']
        if stage == 5:
            assert receipt['t5_anchor_max_abs'] == 0
        for layer, result in receipt.get('layers', {}).items():
            before = archived[seed, stage, int(layer)]
            for arm in ('rrs', 'pooled', 'adjusted'):
                observed = result['arms'][arm]
                for key in ('n', 'rank', 'strength'):
                    assert observed[key] == float(before[f'{key}_{arm}'])
                for metric in metric_keys:
                    key = f'{metric}_{arm}'
                    parity[key] = max(parity[key], abs(observed[metric]-float(before[key])))
            row = dict(seed=seed, stage=stage, layer=int(layer), archive_error=result['archive_error'])
            for arm in ARMS:
                observed = result['arms'][arm]
                assert observed['rank'] == 32 and abs(observed['history_rel_error']) < 1e-7
                assert observed['current_ratio'] >= .99-1e-10
                row.update({f'{k}_{arm}':v for k,v in observed.items()})
            assert row['strength_solver_only'] == 0
            measured.append(row)
    assert max(parity.values()) <= 1e-10, parity
    assert len(measured) == 24 and {(r['seed'], r['stage'], r['layer']) for r in measured} == set(archived)
    info = dict(units=24, optimizer_updates=0, archive_max_abs_difference=parity,
                max_abs_history_rel_error=max(abs(r[f'history_rel_error_{a}']) for r in measured for a in ARMS),
                max_archive_subspace_error=max(r['archive_error'] for r in measured),
                solver_current_ratio_range=[min(r['current_ratio_solver_only'] for r in measured),
                                            max(r['current_ratio_solver_only'] for r in measured)])
    info.update({key:summarize(measured,key) for key in metric_keys})
    info['by_seed'] = {seed:{key:summarize([r for r in measured if r['seed']==seed],key) for key in metric_keys}
                       for seed in (0,1)}
    with (out/'PAIRED.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(measured[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(measured)
    (out/'RESULTS.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in info.items() if k != 'by_seed'}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
