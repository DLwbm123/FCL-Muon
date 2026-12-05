"""Build audit tables and paired summaries without importing the model."""

from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean
import sys


ARMS = ('rrs', 'pooled', 'adjusted')


def pair_summary(rows, key):
    values = {arm: [r[key+'_'+arm] for r in rows] for arm in ARMS}
    result = {arm: mean(group) for arm, group in values.items()}
    for a, b in (('pooled', 'rrs'), ('adjusted', 'rrs'), ('adjusted', 'pooled')):
        diff = [x-y for x, y in zip(values[a], values[b], strict=True)]
        result[f'{a}_minus_{b}'] = dict(mean=mean(diff), wins=sum(x>1e-12 for x in diff),
                                      losses=sum(x < -1e-12 for x in diff),
                                      ties=sum(abs(x)<=1e-12 for x in diff))
    return result


def output_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    source, out = map(Path, sys.argv[1:])
    raw = [json.loads(line) for line in source.read_text().splitlines()]
    expected = {(s, t) for s in (0, 1) for t in range(1, 11)}
    assert len(raw) == len(expected) and {(r['seed'], r['stage']) for r in raw} == expected
    graph, fit = [], []
    for receipt in raw:
        label = dict(seed=receipt['seed'], stage=receipt['stage'])
        for split in ('complete', 'support'):
            item = receipt[split]
            graph.append(dict(**label, split=split, images=item['images'], rank_eff=item['effective_rank'],
                              positive_min=item['positive_min'], positive_max=item['positive_max'],
                              **{f'{threshold}_{key}': value for threshold in ('min1', 'min5')
                                 for key, value in item[threshold].items()}))
        for layer, result in receipt.get('layers', {}).items():
            fit.append(dict(**label, layer=int(layer), archive_error=result['archive_error'],
                            history_trace=result['history_trace'], current_trace=result['current_trace'],
                            **{f'{key}_{arm}': value for arm in ARMS for key, value in result['arms'][arm].items()}))
        if receipt['stage'] == 5:
            assert receipt['t5_anchor_max_abs'] == 0
    assert len(fit) == 24 and len({(r['seed'],r['stage'],r['layer']) for r in fit}) == 24
    for row in fit:
        assert all(row[f'rank_{arm}'] == 32 and abs(row[f'history_rel_error_{arm}']) < 1e-7
                   and row[f'current_ratio_{arm}'] >= .99-1e-10 for arm in ARMS)
    output_csv(out/'SUPPORT.csv', graph)
    output_csv(out/'PAIRED.csv', fit)
    summary = dict(units=len(fit), optimizer_updates=0)
    summary.update({key:pair_summary(fit, key) for key in ('macro_margin', 'balanced_acc')})
    summary['strengths'] = {arm:Counter(r[f'strength_{arm}'] for r in fit) for arm in ARMS[1:]}
    summary['max_archive_subspace_error'] = max(row['archive_error'] for row in fit)
    summary['max_abs_history_rel_error'] = max(abs(row[f'history_rel_error_{arm}']) for row in fit for arm in ARMS)
    summary['min_current_ratio'] = min(row[f'current_ratio_{arm}'] for row in fit for arm in ARMS)
    (out/'RESULTS.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
