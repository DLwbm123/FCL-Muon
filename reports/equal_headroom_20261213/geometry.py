"""Retrospective algebra on previously released aggregate CSVs, without any new trajectory."""
import csv
from math import isclose
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / 'rrs_spectrum_replication_20261207'


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def steps():
    rows = read(ORIGINAL/'PER_STAGE.csv')
    out = []
    for seed in '012':
        for basis in ('rrs', 'pca'):
            scores = {}
            for arm in ('equal', 'adamw'):
                group = [r for r in rows if r['basis'] == basis and r['seed'] == seed
                         and r['arm'] == arm and int(r['stage']) > 1]
                assert sorted(int(r['stage']) for r in group) == list(range(2, 11))
                scores[arm] = mean(100*int(r['hits'])/int(r['samples']) for r in group)
                if arm == 'equal':
                    n = missing = zeros = 0
                    for r in group:
                        zeros += int(r['zero_matrix_steps'])
                        active = int(r['matrix_steps']) - int(r['zero_matrix_steps'])
                        rank_sum = float(r['mean_active_rank']) * active
                        assert abs(rank_sum - round(rank_sum)) < 1e-6
                        assert 0 <= round(rank_sum) <= 32*active
                        missing += 32*active - round(rank_sum)
                        n += active
            out.append(dict(seed=seed, basis=basis, nonzero_steps=n, zero_steps=zeros,
                            missing_rank_units=missing, adamw_pct=scores['adamw'],
                            equal_pct=scores['equal'], delta_pp=scores['equal'] - scores['adamw']))
    write('BASIS_INTERACTION.csv', out)
    for b in ('rrs', 'pca'):
        chosen = [r for r in out if r['basis'] == b]
        print(b, 'AIA delta', mean(r['delta_pp'] for r in chosen),
              'positive steps', sum(r['nonzero_steps'] for r in chosen),
              'rank deficit', sum(r['missing_rank_units'] for r in chosen))


def direction():
    rows = read(HERE.parent/'plasticity_aggregation_20261208/PER_MATRIX.csv')
    out = []
    for arm in ('half', 'three_quarters', 'adamw', 'equal'):
        pairs = {}
        for r in rows:
            if r['arm'] != arm:
                continue
            ident = (int(r['stage']), int(r['round']), int(r['layer']), r['projection'])
            record = pairs.setdefault(ident, {})
            assert r['metric'] not in record
            own, cross, net = [float(r[k]) for k in ('own', 'cross', 'net')]
            assert own > 0 and net > 0 and isclose(own + cross, net, rel_tol=1e-8, abs_tol=1e-10)
            record[r['metric']] = (own, net)
        assert len(pairs) == 9*5*12*2
        for stage in [*range(2, 11), 'all']:
            gap, reference, actual = [], [], []
            for ident, metrics in pairs.items():
                if stage != 'all' and ident[0] != stage:
                    continue
                h_own, h_net = metrics['history']
                w_own, w_net = metrics['weight']
                # Keep the observed aggregate weight norm but assign the pre-cross
                # response per unit weight. Compare within the same round, layer and Q/V.
                h_ref = w_net * (h_own / w_own)
                gap.append(100*(h_net/h_ref - 1))
                reference.append(h_ref)
                actual.append(h_net)
            assert len(gap) == (1080 if stage == 'all' else 120)
            out.append(dict(seed=2, arm=arm, stage=stage, matrices=len(gap),
                            positive=sum(x > 0 for x in gap), mean_pct=mean(gap), median_pct=median(gap),
                            mean_abs_pct=mean(abs(x) for x in gap),
                            weighted_pct=100*(sum(actual)/sum(reference)-1)))
        print(out[-1])
    write('DIRECTION.csv', out)


if __name__ == '__main__':
    steps()
    direction()
