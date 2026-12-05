"""Validate archived and live T1–T5 receipts and export the paired results."""

import csv
import json
from pathlib import Path
from statistics import mean
import sys


def read(path):
    return json.loads(path.read_text())


def collect(root, anchor):
    lanes = {'rrs':anchor, 'pooled':root/'01', 'logdet':root/'02'}
    all_rows, quality, by_task = [], {}, []
    reference = None
    for arm, lane in lanes.items():
        directory = lane/'src/reports/rrs_shared'
        if arm != 'rrs':
            prefix = read(directory/'PREFIX.json')
            if (prefix['status'], prefix['tasks'], prefix['all_stage_reloads_verified']) != ('completed', 5, True):
                raise ValueError('Missing completion and reload verification')

        incremental, diagnostics = [], []
        for task in range(1, 6):
            receipt = read(directory/f'T{task}.json')
            if receipt['task'] != task or receipt['status'] != 'evaluated_and_reload_verified':
                raise ValueError('Invalid per-stage receipt')
            stages = [entry['branch_readouts']['full'] for entry in receipt['stages']]
            if len(stages) != task:
                raise ValueError('Unexpected prefix length')
            full = stages[-1]
            cm = full['confusion']
            n = [sum(row) for row in cm]
            hits = [row[i] for i,row in enumerate(cm)]
            split = len(n)-20
            old_n, new_n = sum(n[:split]), sum(n[split:])
            old_hits, new_hits = sum(hits[:split]), sum(hits[split:])
            assert len(n) == 20*task and all(len(row) == len(n) for row in cm)
            assert full['all_seen'] == sum(hits)/sum(n) and full['new_accuracy'] == new_hits/new_n
            assert full['old_accuracy'] == (old_hits/old_n if old_n else None)
            for k, value in enumerate(full['per_task'], start=1):
                assert value == sum(hits[(k-1)*20:k*20])/sum(n[(k-1)*20:k*20])
                by_task.append(dict(arm=arm, stage=task, evaluated_task=k, accuracy_pct=100*value))
            coverage = tuple(receipt[key] for key in ('client_rounds','training_visits','training_steps'))
            incremental.append((coverage, n, full))
            aia = 100*mean(stage['all_seen'] for stage in stages)
            row = dict(arm=arm, stage=task, aia_pct=aia, all_seen_pct=100*full['all_seen'],
                       old_pct=100*full['old_accuracy'] if old_n else None,
                       forgetting_pp=100*full['forgetting'] if old_n else None,
                       new_pct=100*full['new_accuracy'], old_n=old_n, new_n=new_n,
                       old_hits=old_hits, new_hits=new_hits)
            all_rows.append(row)

            if arm != 'rrs' and task >= 2:
                matching = [r['spectral_fit'] for r in receipt['route_records']
                            if r['task'] == task-1 and 'spectral_fit' in r]
                if len(matching) != 1 or set(matching[0]) != {'2','6','11'}:
                    raise ValueError('Missing the deployed selection receipt')
                for layer, entry in matching[0].items():
                    if abs(entry['history_ratio']-1) > 1e-6 or entry['current_ratio'] < .99-1e-6:
                        raise ArithmeticError('Deployed basis violates frozen constraints')
                    diagnostics.append(dict(stage=task, layer=int(layer), **entry))

        if reference is None:
            reference = incremental
        else:
            if incremental[0] != reference[0] or any(a[:2]!=b[:2] for a,b in zip(incremental,reference,strict=True)):
                raise ValueError('T1 anchor or per-stage training/evaluation coverage differs')
            if not (lane/'src/runs/rrs_shared/T5.pt').is_file():
                raise ValueError('Committed T5 checkpoint missing')
        quality[arm] = dict(reused_t1=True, stage_reloads_verified=5, deployed=diagnostics,
                            client_rounds=coverage[0], sample_visits=coverage[1], optimizer_steps=coverage[2])

    final = {r['arm']:r for r in all_rows if r['stage']==5}
    delta = {}
    for a,b in (('pooled','rrs'),('logdet','rrs'),('logdet','pooled')):
        delta[f'{a}_minus_{b}'] = {k:final[a][k]-final[b][k] for k in
                                  ('aia_pct','all_seen_pct','old_pct','forgetting_pp','new_pct')}
    return dict(status='completed', seed=0, stages=5, readout='full', final=final,
                differences_pp=delta, per_stage=all_rows, per_task=by_task, quality=quality)


def write_report(payload, out):
    assert payload['status'] == 'completed' and len(payload['per_stage']) == 15
    (out/'RESULTS.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    for name,key in (('PER_STAGE.csv','per_stage'), ('PER_TASK.csv','per_task')):
        rows = payload[key]
        with (out/name).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    if sys.argv[1] == 'collect':
        print(json.dumps(collect(Path(sys.argv[2]), Path(sys.argv[3])), allow_nan=False))
    elif sys.argv[1] == 'write':
        write_report(json.load(sys.stdin), Path(sys.argv[2]))
    else:
        raise ValueError('Expected collect or write')
