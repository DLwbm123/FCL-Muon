"""Descriptive summaries of published counts and energies, separate from the gate."""
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean
import sys

from analyze import PERIODS, emit, integer, read


def changes(root):
    counts = integer(read(root / 'PER_STAGE.csv'))
    by_key = {(r['seed'], r['stage'], r['arm']): r for r in counts}
    outcomes = integer(read(root / 'FLOWS.csv'))
    rows = []
    for window, stages in PERIODS.items():
        for group in ('old', 'new'):
            records = []
            for g in outcomes:
                s, t = g['seed'], g['stage']
                if g['group'] != group or t not in stages:
                    continue
                f, w = (by_key[s, t, a] for a in 'FW')
                n = g['samples']
                assert n == f[group+'_n'] == w[group+'_n']
                gain = g['J_to_H'] + g['I_to_H']
                loss = g['H_to_J'] + g['H_to_I']
                net = w[group+'_hits'] - f[group+'_hits']
                within = w[group+'_within_hits'] - f[group+'_within_hits']
                assert net == gain - loss == g['direct'] + g['other']
                records.append(dict(
                    observations=n, gained=gain, lost=loss, net=net,
                    direct=g['direct'], other=g['other'], within=within,
                    stolen=within-net, accuracy_pp=100*net/n, within_pp=100*within/n,
                    stolen_pp=100*(within-net)/n, direct_pp=100*g['direct']/n,
                    other_pp=100*g['other']/n, all_contribution_pp=100*net/f['samples'],
                    within_contribution_pp=100*within/f['samples'],
                    stolen_penalty_pp=100*(within-net)/f['samples']))
            assert len(records) == 3*len(stages)
            rows.append(dict(window=window, group=group, pairs=len(records), **{
                k: (mean if k.endswith('_pp') else sum)(r[k] for r in records)
                for k in records[0]}))
    return rows


def geometry(root):
    blocks = defaultdict(list)
    key = lambda r: tuple(int(r[k]) for k in ('seed','stage','round'))
    for b in read(root / 'BLOCKS.csv'):
        blocks[key(b)].append(b)
    values = []
    for r in read(root / 'ROUNDS.csv'):
        s, t, j = key(r)
        x = {k:float(v) for k,v in r.items()}
        layer = blocks[s,t,j]
        assert sorted(int(b['block']) for b in layer) == list(range(24))
        def share(metric):
            name = metric + '_R'
            total = sum(float(b[name]) for b in layer)
            assert isclose(total, x[name], rel_tol=1e-9)
            last = sum(float(b[name]) for b in layer if int(b['block']) >= 22)
            return 100*last/total
        values.append((t,j,dict(
            fit_reduction_pct=100*(1-x['loss_W']/x['loss_F']),
            step_ratio=x['step_W']/x['step_F'],
            current_energy_ratio=x['current_W']/x['current_F'],
            history_energy_ratio=x['history_W']/x['history_F'],
            last_current_R_pct=share('current'), last_history_R_pct=share('history'))))
    assert len(blocks) == len(values) == 135
    rows = []
    for window, stages in PERIODS.items():
        for j in ([0,1,2,3,4,5] if window == 'main' else [0]):
            group = [r for t, i, r in values if t in stages and (not j or i == j)]
            assert len(group) == len(stages)*3*(1 if j else 5)
            rows.append(dict(window=window, round=j or 'all', count=len(group),
                             **{k:mean(a[k] for a in group) for k in group[0]}))
    return rows


def by_arrival(root):
    table = integer(read(root / 'COHORTS.csv'))
    by_key = {(r['seed'],r['stage'],r['source'],r['arm']): r for r in table}
    assert len(by_key) == 330
    results = []
    for t in range(1,11):
        for source in range(1,t+1):
            hits_f, hits_w, n, pp = 0, 0, 0, []
            for s in range(3):
                f, w = (by_key[s,t,source,arm] for arm in 'FW')
                assert f['samples'] == w['samples'] > 0
                n += f['samples']
                hits_f += f['hits']
                hits_w += w['hits']
                pp.append(100*(w['hits']-f['hits'])/f['samples'])
            results.append(dict(stage=t,source=source,observations=n,hits_F=hits_f,
                       hits_W=hits_w,net=hits_w-hits_f,seed0_pp=pp[0],seed1_pp=pp[1],
                       seed2_pp=pp[2],mean_pp=mean(pp)))
    return results


def summarize(root, dest):
    emit(dest / 'HIT_CHANGES.csv', changes(root))
    emit(dest / 'GEOMETRY.csv', geometry(root))
    emit(dest / 'COHORT_GAPS.csv', by_arrival(root))


if __name__ == '__main__':
    source = Path(__file__).resolve().parent
    summarize(source, Path(sys.argv[1]) if len(sys.argv)>1 else source)
