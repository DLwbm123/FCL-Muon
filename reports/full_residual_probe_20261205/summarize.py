"""Summarize paired Spearman correlations from the frozen diagnostic receipts."""

import csv
from itertools import groupby
import json
from pathlib import Path
from statistics import correlation, mean
import sys


def average_ranks(values):
    result = [0.0] * len(values)
    pos = 0
    for _, indices in groupby(sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__):
        tied = list(indices)
        for i in tied:
            result[i] = pos + (1 + len(tied)) / 2
        pos += len(tied)
    return result


def compare(rows, raw, residual, target):
    ranked_target = average_ranks([row[target] for row in rows])
    raw_rho, residual_rho = [correlation(average_ranks([r[key] for r in rows]), ranked_target)
                             for key in (raw, residual)]
    return dict(raw_rho=raw_rho, residual_rho=residual_rho, difference=residual_rho-raw_rho)


def compare_all(rows):
    return {
        'logit': compare(rows, 'raw_logit', 'residual_logit', 'old_error_logit'),
        'class_mean_logit': compare(rows, 'raw_logit', 'residual_logit', 'old_class_mean_error_logit'),
        'feature': compare(rows, 'raw_feature', 'residual_feature', 'old_error_feature'),
    }


def aggregate(rows):
    return {metric: dict(raw_rho=mean(r[metric]['raw_rho'] for r in rows),
                         residual_rho=mean(r[metric]['residual_rho'] for r in rows),
                         difference=mean(r[metric]['difference'] for r in rows),
                         improved=sum(r[metric]['difference'] > 1e-12 for r in rows),
                         n_groups=len(rows))
            for metric in ('logit', 'class_mean_logit', 'feature')}


def main():
    source, output = map(Path, sys.argv[1:])
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    expected = {(s, t, b, r) for s in (0, 1) for t in range(2, 6) for b in (2, 6, 11)
                for r in (0, 4, 8, 12, 16, 20, 24, 28)}
    keys = [(r['seed'], r['stage'], r['block'], r['row']) for r in rows]
    if set(keys) != expected or len(keys) != len(expected):
        raise ValueError('Incomplete or duplicated planned probes')
    rows.sort(key=lambda r: (r['seed'], r['stage'], r['block'], r['row']))
    stages, blocks = [], []
    for (seed, stage), group in groupby(rows, key=lambda r: (r['seed'], r['stage'])):
        group = list(group)
        stages.append(dict(seed=seed, stage=stage, current_n=group[0]['current_n'], old_n=group[0]['old_n'],
                           **compare_all(group)))
        for block, local in groupby(group, key=lambda r: r['block']):
            blocks.append(dict(seed=seed, stage=stage, block=block, **compare_all(list(local))))
    result = dict(probes=len(rows), optimizer_updates=0, stage_average=aggregate(stages),
                  within_block_average=aggregate(blocks), stages=stages, blocks=blocks)
    (output / 'RESULTS.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    with (output / 'PROBES.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k: result[k] for k in ('stage_average', 'within_block_average')}, indent=2))


if __name__ == '__main__':
    main()
