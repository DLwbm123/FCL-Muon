"""Prepare count anchors from public tables without reading any model."""
import csv
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
KEY = ('condition', 'basis', 'seed', 'arm', 'stage', 'cell')
CELLS = ('actual', 'one_step', 'joint')
ARMS = ('adamw', 'equal')
MAIN = [('default', basis, seed, arm) for basis in ('rrs', 'pca')
        for seed in range(3) for arm in ARMS]
EXTRA = [(c, 'rrs', 2, a) for c in ('alpha', 'partial') for a in ARMS]
# Complete cached replays first. Then pair both RRS variants and the remaining bases.
PLAN = [MAIN[i] for i in (0,2,1,3,4,5)] + EXTRA + MAIN[6:]
COUNTS = ('samples', 'hits', 'old_n', 'new_n', 'old_hits', 'new_hits',
          'old_within_hits', 'old_to_new', 'new_to_old', 'new_within_hits',
          'old_gain', 'old_loss', 'new_gain', 'new_loss')


def read(p):
    with p.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def ident(r):
    return tuple(int(r[k]) if k in ('seed','stage') else r[k] for k in KEY)


def save(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def build():
    book = {}

    def insert(key, r):
        if key[:4] not in PLAN or key[-1] not in CELLS:
            return
        row = book.setdefault(key, {**dict(zip(KEY,key)), **dict.fromkeys(COUNTS,'')})
        for k in COUNTS:
            if r.get(k, '') != '':
                v = int(r[k])
                assert row[k] in ('',v), (key,k,row[k],v)
                row[k] = v

    for sub in ['sync_compatibility_20261215','equal_headroom_20261213','late_pairs_20261212']:
        for r in read(BASE.parent/sub/'PER_STAGE.csv'):
            if r.get('dataset','ir') != 'ir' or r.get('condition') in ('order','cifar'):
                continue
            r.setdefault('condition','default')
            r.setdefault('basis','rrs')
            r.setdefault('cell','actual')
            insert(ident(r),r)
    for r in read(BASE.parent/'competition_recovery_20261216'/'PER_STAGE.csv'):
        if r['cell'] == 'actual':
            k = ('default','rrs',int(r['seed']),r['arm'],int(r['stage']),'actual')
            insert(k, dict(old_hits=r['zero_old'],new_hits=r['zero_new'],
                           old_within_hits=r['old_ceiling'],new_within_hits=r['new_ceiling']))
    for spec in PLAN:
        for t in range(1,11):
            k=spec+(t,'actual')
            assert all(book[k][m]!='' for m in COUNTS[:9]),k
    return book


if __name__ == '__main__':
    b=build()
    save(Path(sys.argv[1])/'anchors.csv',[b[k] for k in sorted(b)])
    print('Archives',len(PLAN),'anchor rows',len(b))
