"""Recheck the frozen protocol from aggregate counts alone. No torch dependency."""
import csv
from itertools import product
from math import isclose, isfinite, hypot
from pathlib import Path

from rules import POINTS, HEADS, BASE, EPS, initial, nearest, midpoint

HERE = Path(__file__).resolve().parent
SIZES = {2: (543, 716), 5: (2498, 620), 10: (5529, 471)}
SPLIT = dict(zip(POINTS, [(1616, 522, 517), (1499, 485, 479), (1260, 400, 398),
                         (1616, 522, 517), (1502, 483, 478), (1255, 407, 396)], strict=True))
GROUPS = ('q', 'v', 'old', 'new')
LEARN = ('learned', 'missing', 'rescued', 'extra_lost', 'learned_kept')
REF = dict(start='start', F1='F_low', Fs='F_high', W='W_high')
PAIRED = ('start', 'fed', 'match', 'W')
COUNTS = ('n', 'hits', 'within', 'cross', 'stolen', 'kept',
          *(k+'_'+v for k, v in product(PAIRED, ('lost','gained'))))
COUNT_COLS = [g+'_'+k for g, k in product(GROUPS, COUNTS)]
STRING = {'arm', 'head', 'selected', 'primary', 'selected_rebuilt', 'selected_frozen'}
INTS = set(COUNT_COLS) | set(LEARN) | {
    'seed', 'stage', 'slot', 'fit', 'query', 'q_rebuilt', 'q_frozen', 'test_read_in_trial',
    'train_steps', 'train_loaded', 'test_loaded', 'shuffle_min_rank', 'old_test', 'new_test',
    'peak_bytes', 'fit_n', 'support_n', 'fit_min', 'support_min', 'tracked'}


def read(file):
    with file.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert rows
    for row in rows:
        for k,v in row.items():
            if k not in STRING:
                value = None if v=='' else int(v) if k in INTS else float(v)
                assert value is None or isfinite(value)
                row[k] = value
    return rows


def write(file, rows):
    rows = list(rows)
    assert rows
    with file.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def eq(x,y):
    assert isclose(x,y,rel_tol=1.e-10,abs_tol=1.e-12), (x,y)


def replay_lock(locks, scale):
    """All decisions can be recovered before opening any V/test counts."""
    names = [r['arm'] for r in locks]
    k = len(names)-len(BASE)
    assert 0 <= k <= 2 and names==[*BASE, *['mid'+str(j+1) for j in range(k)]]
    grid = initial(scale)
    hits = {h: {r['arm']:r['q_'+h] for r in locks} for h in HEADS}
    for j in range(k):
        value = midpoint(grid, hits['rebuilt'])
        assert value is not None
        grid['mid'+str(j+1)] = value
    assert midpoint(grid,hits['rebuilt']) is None
    choices = {h: nearest(grid,hits[h]) for h in HEADS}
    for r in locks:
        if r['arm'] in grid:
            eq(r['scale'],grid[r['arm']])
        else:
            assert r['scale'] is None
        assert r['test_read_in_trial']==0
        assert all(choices[h]==r['selected_'+h] for h in HEADS)
    return grid, choices


def check_geometry(pt, checks, grid):
    f,w = checks['F1'], checks['W']
    a, ortho, s = w['a'],w['ortho_ratio'],w['s']
    eq(s,w['norm_B']/f['norm_B'])
    eq(s,hypot(a,ortho))
    assert min(ortho,w['shuffle_raw_ortho'])>1e-10 and s>2
    for name,r in checks.items():
        assert (r['old_test'],r['new_test'])==SIZES[pt[1]]
        assert r['train_steps']==0 and r['peak_bytes']>0
        assert r['fit_n']==SPLIT[pt][0] and r['support_n']==sum(SPLIT[pt][:2])
        assert min(r['fit_min'],r['support_min'],r['shuffle_min_rank'])>0
        assert max(r[x] for x in ('fit_error','support_error','scale_error',
                                   'solve_residual','shuffle_residual'))<=1.e-6
        assert r['ref_loss_max_abs']<=1.e-7
        assert max(r[x] for x in ('max_abs_reference','max_projector','max_deploy_error'))<=1.e-5
        for field in ('a','ortho_ratio','s','shuffle_cos','shuffle_raw_ortho'):
            eq(w[field],r[field])
        sign = dict(W=1.,flip=-1.,shuffle=w['shuffle_cos'])
        along = grid.get(name,0. if name=='start' else a)
        expected = s if name in sign else abs(along)
        for field in ('norm_B','norm_BA'):
            assert abs(r[field]/f[field]-expected)<=1.e-5
        assert abs(r['projection']-along)<=1.e-5
        assert abs(r['orthogonal']-(ortho if name in sign else 0.))<=1.e-5
        if name in sign:
            assert abs(r['cosine_U']-sign[name])<=1.e-5
        else:
            assert r['cosine_U'] is None
        if name=='start':
            assert r['norm_B']==r['norm_BA']==0 and max(r['support_shift'],r['fit_shift'])<1.e-10


def check_pair(row,lookup):
    """Counts for a client share examples under a given readout and start."""
    start, fed = lookup['start'], lookup['F1']
    for g0 in GROUPS:
        g = g0+'_'
        n,h = row[g+'n'],row[g+'hits']
        assert n>0 and all(0<=row[g+x]<=n for x in COUNTS)
        assert row[g+'stolen']==row[g+'within']-h<=row[g+'cross']<=n-h
        assert row[g+'kept']==h-row[g+'start_gained']==start[g+'hits']-row[g+'start_lost']
        assert row[g+'loss']>=0
        eq(row[g+'R'],start[g+'loss']-row[g+'loss'])
        for tag,a in zip(PAIRED,('start','F1',row['selected'],'W'),strict=True):
            c = lookup[a][g+'hits']
            extra,lost = (row[g+tag+'_'+v] for v in ('gained','lost'))
            assert h-c==extra-lost and lost<=min(c,n-h) and extra<=min(h,n-c)
            if row['arm']==a:
                assert extra==lost==0
    if row['head']=='rebuilt':
        assert all(row[k] is None for k in LEARN)
        return
    assert row['learned']==fed['learned'] and row['missing']==fed['missing']
    assert 0<=row['rescued']<=row['missing']<=row['learned']<=row['v_n']-start['v_hits']
    assert 0<=row['extra_lost']<=row['learned']-row['missing']
    assert row['learned_kept']==row['learned']-row['missing']+row['rescued']-row['extra_lost']
    assert row['rescued']<=row['v_fed_gained'] and row['extra_lost']<=row['v_fed_lost']
    assert row['learned_kept']<=row['v_start_gained']


def validate(pt, rows, locks, checks, prior=None):
    assert all((r['seed'],r['stage'])==pt for r in [*locks,*checks,*rows])
    arms = tuple(r['arm'] for r in locks)
    meta = {r['arm']:r for r in checks}
    assert set(meta)==set(arms) and len(meta)==len(checks)
    grid,choices = replay_lock(locks,meta['W']['s'])
    check_geometry(pt,meta,grid)
    index = {(r['head'],r['arm'],r['slot']):r for r in rows}
    assert len(index)==len(rows) and set(index)==set(product(HEADS,arms,range(10)))
    common = [index['frozen','start',k] for k in range(10)]
    totals = tuple(sum(r[x] for r in common) for x in ('fit','query','v_n','old_n','new_n'))
    assert totals == SPLIT[pt]+SIZES[pt[1]]
    for lock in locks:
        assert lock['q_n']==totals[1]
        for h in HEADS:
            assert lock['q_'+h]==sum(index[h,lock['arm'],k]['q_hits'] for k in range(10))
    for h,k in product(HEADS,range(10)):
        lookup = {a:index[h,a,k] for a in arms}
        for a,r in lookup.items():
            assert r['scale']==grid.get(a) and r['selected']==choices[h]
            assert r['primary']==choices['rebuilt'] and r['q_n']==r['query']
            for key in ('fit','query','v_n','old_n','new_n'):
                assert r[key]==common[k][key]
            eq(r['weight'],(r['fit']+r['query'])/sum(totals[:2]))
            check_pair(r,lookup)
            if prior is not None and h=='frozen' and a in REF:
                prev = prior[pt[0],pt[1],REF[a],k]
                for name in (*LEARN,'fit','query',*(c for c in COUNT_COLS
                             if not c.startswith('q_') and '_match_' not in c and '_W_' not in c)):
                    assert r[name]==prev[name], (pt,k,a,name)
                for g in ('v','old','new'):
                    assert abs(r[g+'_loss']-prev[g+'_loss'])<=1.e-7
    return arms,grid,choices,index,meta


def check_end(rows):
    assert len(rows)==2 and {r['seed'] for r in rows}=={0,1}
    for r in rows:
        assert r['train_steps']==0 and r['test_loaded']==sum(sum(v) for v in SIZES.values())
        assert max(r[k] for k in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'))<=1e-5
