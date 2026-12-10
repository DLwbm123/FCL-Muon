import random

from fcl.data import upstream_split


def configure(p, condition):
    m = p.manifest
    parts = m['partitions']
    if condition == 'order':
        order = [0, 2, 4, 1, 3, 5, 6, 7, 8, 9]
        c = p.cfg['cpt']
        for raw, split in zip(p.raw, ('train', 'test')):
            labels = [order.index(y // c) * c + y % c for y in raw.targets]
            raw.targets = labels
            m['labels'][split] = labels
            parts[split] = [parts[split][i] for i in order]
        m['class_order'] = [i*c+j for i in order for j in range(c)]
    if condition == 'alpha':
        p.cfg['alpha'] = 0.5
        split = upstream_split(*[m['labels'][s] for s in ('train', 'test')],
                               p.cfg['cpt'], 10, 0.5, p.cfg['seed'])
        for t in range(1, 10):
            assert sorted(sum(split['train'][t], [])) == sorted(sum(parts['train'][t], []))
            parts['train'][t] = split['train'][t]
    roster = {}
    if condition == 'partial':
        p.cfg['clients'] = 8
        for t in range(1, 10):
            rng = random.Random(20261210 + t)
            groups = parts['train'][t]
            choices = list(__import__('itertools').combinations(range(10), 8))
            rng.shuffle(choices)
            for ids in choices:
                active = [groups[k] for k in ids]
                labels = {m['labels']['train'][i] for group in active for i in group}
                if all(active) and len(labels) == p.cfg['cpt']:
                    parts['train'][t] = active
                    roster[t + 1] = ids
                    break
            else:
                raise ValueError(f'No admissible roster T{t+1}')
    return roster
