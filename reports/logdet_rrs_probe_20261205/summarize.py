"""Audit protocol matching and summarize log-det against the paired controls."""

import csv
import json
from pathlib import Path
from statistics import mean
import sys


ARMS = ('rrs', 'solver_only', 'pooled', 'logdet')
METRICS = ('macro_margin', 'balanced_acc')


def aggregate(rows):
    summary = {}
    for key in METRICS:
        scale = 100 if key == 'balanced_acc' else 1
        values = {arm: [scale*r[f'{key}_{arm}'] for r in rows] for arm in ARMS}
        scores = {arm:mean(v) for arm, v in values.items()}
        for control in ('pooled', 'rrs'):
            diffs = [a-b for a,b in zip(values['logdet'], values[control], strict=True)]
            scores[f'logdet_minus_{control}'] = dict(mean=mean(diffs),
                                                     wins=sum(d>1e-12 for d in diffs),
                                                     ties=sum(abs(d)<=1e-12 for d in diffs),
                                                     losses=sum(d < -1e-12 for d in diffs))
        summary[key] = scores
    return summary


def main():
    input_path, archive_path, output = map(Path, sys.argv[1:])
    raw = [json.loads(line) for line in input_path.read_text().splitlines()]
    with archive_path.open() as stream:
        archive = {(int(r['seed']), int(r['stage']), int(r['layer'])):r for r in csv.DictReader(stream)}
    rows = []
    parity = {f'{metric}_{a}':0. for metric in METRICS for a in ARMS[:-1]}
    for receipt in raw:
        seed, stage = receipt['seed'], receipt['stage']
        if stage == 5:
            assert receipt['t5_anchor_max_abs'] == 0
        for layer, result in receipt.get('layers', {}).items():
            before = archive[seed, stage, int(layer)]
            row = dict(seed=seed, stage=stage, layer=int(layer), archive_error=result['archive_error'])
            for arm in ARMS:
                observed = result['arms'][arm]
                assert observed['rank'] == 32 and abs(observed['history_rel_error']) < 1e-7
                assert observed['current_ratio'] >= .99-1e-10 and observed['n'] == int(before['n_rrs'])
                if arm != 'logdet':
                    for metric in METRICS:
                        key = f'{metric}_{arm}'
                        parity[key] = max(parity[key], abs(observed[metric]-float(before[key])))
                row.update({f'{k}_{arm}':v for k,v in observed.items()})
            rows.append(row)
    assert len(archive) == len(rows) == 24 and {(r['seed'],r['stage'],r['layer']) for r in rows} == set(archive)
    assert max(parity.values()) <= 1e-10, parity
    scores = dict(units=24, optimizer_updates=0, archive_max_abs_difference=parity, **aggregate(rows),
                  max_abs_history_rel_error=max(abs(r[f'history_rel_error_{a}']) for r in rows for a in ARMS),
                  coverage_ranges={a:[min(r[f'current_ratio_{a}'] for r in rows),
                                      max(r[f'current_ratio_{a}'] for r in rows)] for a in ARMS},
                  mean_logdet_gain=mean(r['logdet_end_logdet']-r['logdet_start_logdet'] for r in rows),
                  improved_fit=sum(r['logdet_end_logdet']>r['logdet_start_logdet'] for r in rows),
                  steps_range=[min(r['accepted_steps_logdet'] for r in rows),
                               max(r['accepted_steps_logdet'] for r in rows)],
                  hit_iteration_cap=sum(r['accepted_steps_logdet']==32 for r in rows))
    scores['by_seed'] = {seed:aggregate([r for r in rows if r['seed']==seed]) for seed in (0,1)}
    scores['by_layer'] = {layer:aggregate([r for r in rows if r['layer']==layer]) for layer in (2,6,11)}
    with (output/'PAIRED.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (output/'RESULTS.json').write_text(json.dumps(scores, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in scores.items() if k not in ('by_seed','by_layer')}, indent=2))


if __name__ == '__main__':
    main()
