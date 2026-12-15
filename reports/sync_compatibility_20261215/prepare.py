"""Collect public count anchors from adjacent published studies, with no fitting."""
import csv
from pathlib import Path

BASE = Path(__file__).resolve().parent
KEYS = ('dataset','basis','seed','arm','stage')
FIELDS = ('samples','hits','old_n','new_n','old_hits','new_hits',
          'old_within_hits','old_to_new','new_to_old')


def read(folder):
    with (BASE.parent/folder/'PER_STAGE.csv').open() as f:
        return list(csv.DictReader(f))


def build():
    refs = {}
    def insert(dataset,basis,seed,arm,r):
        key = (dataset,basis,int(seed),arm,int(r['stage']))
        assert key not in refs
        refs[key] = dict(zip(KEYS,key),**{k:int(r[k]) for k in FIELDS})

    for r in read('rrs_spectrum_replication_20261207'):
        insert('ir',r['basis'],r['seed'],r['arm'],r)
    for r in read('plasticity_aggregation_20261208'):
        if r['arm'] in ('half','three_quarters'):
            insert('ir','rrs',2,r['arm'],r)
    for r in read('late_pairs_20261212'):
        if r['condition']=='cifar' and r['arm'] in ('adamw','equal'):
            insert('cifar','rrs',1,r['arm'],r)
    assert len(refs)==160

    def joint(key,r):
        for f in FIELDS[:6]:
            refs[key]['joint_'+f]=int(r[f])

    for r in read('equal_headroom_20261213'):
        if r['condition']=='default' and r['cell']=='joint':
            joint((r['dataset'],'rrs',int(r['seed']),r['arm'],int(r['stage'])),r)
    for r in read('oat_backfill_20261201'):
        if r['track']=='A0' and r['readout']=='oracle_rank64':
            joint(('ir','rrs',int(r['seed']),'adamw',int(r['task'])),r)
    assert sum('joint_hits' in r for r in refs.values())==70
    for (data,basis,seed,arm,t),r in refs.items():
        if t==1:
            assert all(r[k]==refs[data,'rrs',seed,'equal',1][k] for k in FIELDS)
    return refs


if __name__=='__main__':
    refs=build()
    with (BASE/'control.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=KEYS+FIELDS+tuple('joint_'+k for k in FIELDS[:6]),lineterminator='\n')
        w.writeheader()
        w.writerows(refs[k] for k in sorted(refs))
