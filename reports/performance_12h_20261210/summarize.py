"""Export completed stage receipts. Partial comparisons use the largest joint prefix."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def emit(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path, help='local mirror containing numeric lane directories and stage receipts')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = ['cifar', 'cifar', 'cifar', 'alpha', 'alpha', 'partial', 'partial', 'order', 'order']
    trajectories = {}
    rows = []
    for i,name in enumerate(names):
        stages = sorted((args.root/str(i)).glob('stage[0-9][0-9].json'))
        seq = []
        for t, path in enumerate(stages, 1):
            d = json.loads(path.read_text())
            c = d['counts']
            assert d['stage'] == t and c['hits'] == c['old_hits'] + c['new_hits']
            assert c['samples'] == c['old_n'] + c['new_n']
            row = dict(condition=name, arm=d['arm'], seed=d['seed'], stage=t,
                       **{k:c[k] for k in ('samples','hits','old_n','old_hits','new_n','new_hits','old_within_hits','old_to_new','new_to_old')},
                       all_pct=100*c['hits']/c['samples'], old_pct=100*c['old_hits']/c['old_n'] if t>1 else None,
                       new_pct=100*c['new_hits']/c['new_n'], local_steps=d.get('local_steps'), visits=d.get('visits'),
                       protocol_bytes_json=json.dumps(d.get('communication'),sort_keys=True))
            rows.append(row)
            seq.append(row)
        trajectories[i] = seq
    emit(args.out/'PER_STAGE.csv',rows)
    pairs = []
    for i,j in [(0,1),(0,2),(3,4),(5,6),(7,8)]:
        a,b=trajectories[i],trajectories[j]
        h=min(len(a),len(b))
        for t in range(2,h+1):
            for x,y in zip(a[:t],b[:t]):
                assert all(x[k]==y[k] for k in ('stage','samples','old_n','new_n'))
            pairs.append(dict(condition=a[0]['condition'], arm=a[0]['arm'], comparator=b[0]['arm'], through=t,
                              aia_delta_pp=mean(x['all_pct']-y['all_pct'] for x,y in zip(a[:t],b[:t])),
                              post_t1_aia_delta_pp=mean(x['all_pct']-y['all_pct'] for x,y in zip(a[1:t],b[1:t])),
                              old_delta_pp=a[t-1]['old_pct']-b[t-1]['old_pct'],
                              new_delta_pp=a[t-1]['new_pct']-b[t-1]['new_pct']))
    emit(args.out/'PAIRED.csv', pairs)


if __name__=='__main__':
    main()
