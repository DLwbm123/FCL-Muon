"""Reconstruct every reported decision using public aggregate counts."""
from pathlib import Path
from statistics import mean
import csv
import math
import os


BASE = Path(__file__).resolve().parent
PRIOR = BASE.parent/'input_equal_20261216'
ARMS = 'EWRJKGD'
SEEDS = (0,1,2)
POINTS = [(s,t) for s in SEEDS for t in (4,7,9)]
COUNTS = ['hits','within','cross','stolen']
COMPARISONS = ['JE','JW','JR','JK','JG','JD','RE','WE','interaction']


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name,rows):
    assert rows and all(x.keys()==rows[0].keys() for x in rows)
    with (BASE/(name+'.csv')).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def source(name):
    return read(BASE/(name+'.csv'))


def collect(folder):
    def join(pattern,keys):
        return [row for args in keys for row in read(folder/(pattern.format(*args)+'.csv'))]
    for label,filename in [('CHECKS','end_{}'),('RESTORE','ref_{}')]:
        save(label,join(filename,[(s,) for s in SEEDS]))
    for label,prefix in [('PER_STAGE','sides'),('CLIENTS','clients'),('CHANGES','changes'),('CERT','cert')]:
        save(label,join(prefix+'_{}_{}',POINTS))
    save('TRAINING',join('writes_{}_{}_{}',[(s,t,m) for s,t in POINTS for m in ARMS[2:]]))


def by(rows,**keys):
    return [r for r in rows if all(str(r[k])==str(v) for k,v in keys.items())]


def single(rows,**keys):
    result, = by(rows,**keys)
    return result


def verify():
    checks,restore = source('CHECKS'),source('RESTORE')
    assert len(restore)==27 and len(checks)==3
    for seed in SEEDS:
        r = single(checks,seed=seed)
        for field in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'):
            assert 0.<=float(r[field])<=1.e-5
        points = by(restore,seed=seed)
        assert sorted(int(v['stage']) for v in points)==list(range(2,11))
        assert all(0<=float(x[k])<=1.e-5 for x in points for k in ('max_abs_reference','max_projector'))
    cert = source('CERT')
    assert len(cert)==324
    for r in cert:
        assert float(r['history_ratio'])<=1.0000001 and float(r['worst_ratio'])>=.99999
        assert float(r['row_error'])<=2.e-5 and float(r['base_distance'])<1.e-5
        assert float(r['graph_norm'])<=.9990001
        assert int(r['k_bytes'])==10*2*64*65//2*4
        if r['arm']=='G':
            assert float(r['sine_F'])<1.e-5
        elif r['choice']=='accepted':
            assert float(r['client_drop' if r['arm']=='J' else 'pooled_drop'])>0.
        else:
            assert float(r['displacement'])==0.
    basis = []
    for s,t in POINTS:
        group = by(cert,seed=s,stage=t)
        for layer in range(12):
            j,k,g = [single(group,layer=layer,arm=m) for m in 'JKG']
            assert abs(float(j['displacement'])-float(g['displacement']))<2.e-5
        for m in 'JKG':
            a = by(group,arm=m)
            basis.append(dict(seed=s,stage=t,arm=m,accepted=sum(x['choice']=='accepted' for x in a),
                              changed=sum(float(x['displacement'])>0 for x in a),
                              min_ratio=min(float(x['worst_ratio']) for x in a),
                              max_history=max(float(x['history_ratio']) for x in a),
                              mean_history=mean(float(x['history_ratio']) for x in a),
                              mean_sine_F=mean(float(x['sine_F']) for x in a),
                              total_shift=math.sqrt(sum(float(x['displacement'])**2 for x in a)),
                              client_drop=sum(float(x['client_drop']) for x in a),
                              pooled_drop=sum(float(x['pooled_drop']) for x in a),
                              up_bytes=sum(int(x['k_bytes']) for x in a)))
    save('BASIS',basis)
    print('eligible layers',sum(r['accepted'] for r in by(basis,arm='J')))


def audit():
    steps,cells,swaps,rows = [source(x) for x in ('TRAINING','CLIENTS','CHANGES','PER_STAGE')]
    prior = read(PRIOR/'PER_STAGE.csv')
    prior_cells = read(PRIOR/'CLIENTS.csv')
    prior_steps = by(read(PRIOR/'SHADOW_CLIENT.csv'),arm='E')
    assert [len(x) for x in [steps,cells,swaps,rows]]==[450,630,450,63]
    for s,t in POINTS:
        pt = dict(seed=s,stage=t)
        control = single(prior,**pt,arm='E')
        for arm in ARMS:
            key = dict(**pt,arm=arm)
            a = single(rows,**key)
            if arm in 'EW':
                orig = single(prior,**key)
                assert all(v==orig[k] for k,v in a.items())
            for field in ('samples','old_n','new_n','val_n','support'):
                assert int(a[field])==int(control[field])
            group = by(cells,**key)
            assert sorted(int(x['slot']) for x in group)==list(range(10))
            for field in ['n']+COUNTS:
                assert sum(int(x[field]) for x in group)==int(a['val_'+field])
            assert sum(int(x['support']) for x in group)==int(control['support'])
            assert int(a['hits'])==int(a['old_hits'])+int(a['new_hits'])
            assert int(a['samples'])==int(a['old_n'])+int(a['new_n'])
            for pop in ('val','old','new'):
                n,h,w,c,b = [int(a[pop+'_'+k]) for k in ['n']+COUNTS]
                assert 0<=h<=w<=n and w-h==b and b<=c<=n
            local = by(steps,**key)
            changed = by(swaps,**key)
            for x in group:
                slot = x['slot']
                if arm in 'EW':
                    o = single(prior_cells,**key,slot=slot)
                    assert all(o[k]==v for k,v in x.items())
                    continue
                ref = single(prior_cells,**pt,arm='W',slot=slot)
                z = single(changed,slot=slot)
                assert int(z['hits'])-int(ref['hits'])==int(z['won'])-int(z['lost'])
                assert int(z['within'])-int(ref['within'])==int(z['within_won'])-int(z['within_lost'])
                assert all(x[k]==z[k] for k in ['n']+COUNTS)
                b = single(local,slot=slot)
                record = single(prior_steps,**pt,slot=slot)
                assert all(b[k]==record[k] for k in ('steps','visits'))
                assert b['n']==record['support']==x['support'] and int(b['visits'])==5*int(b['n'])
                assert float(b['step_sum'])>0
    return rows


def numbers(r):
    result = dict(all_seen=100*int(r['hits'])/int(r['samples']))
    for g in ('val','old','new'):
        for f in COUNTS:
            field = g+'_'+f
            result[field] = 100*int(r[field])/int(r[g+'_n'])
    return result


def compare(rows):
    pairs = []
    for s,t in POINTS:
        group = {x['arm']:x for x in by(rows,seed=s,stage=t)}
        values = {k:numbers(x) for k,x in group.items()}
        for key in COMPARISONS:
            contrasts = [('J','R'),('E','W')] if key=='interaction' else [tuple(key)]
            rates = {k+'_pp':sum(values[a][k]-values[b][k] for a,b in contrasts) for k in values['J']}
            counts = {k+'_net':sum(int(group[a][k])-int(group[b][k]) for a,b in contrasts)
                      for k in ('hits','val_hits','val_within','val_stolen','old_hits','new_hits','old_within','new_within')}
            pairs.append(dict(seed=s,stage=t,contrast=key,**rates,**counts))
    save('PAIRS',pairs)
    summary,means = [],[]
    for seed in (*SEEDS,'all'):
        group = rows if seed=='all' else by(rows,seed=seed)
        for m in ARMS:
            part = by(group,arm=m)
            means.append(dict(seed=seed,arm=m,
                              **{k:mean(numbers(r)[k] for r in part) for k in numbers(part[0])},
                              **{k+'_sum':sum(int(r[k]) for r in part) for k in ('val_hits','val_n','old_hits','old_n','new_hits','new_n','hits','samples')}))
        for key in COMPARISONS:
            part = by(pairs,contrast=key)
            if seed!='all':
                part = by(part,seed=seed)
            summary.append(dict(seed=seed,contrast=key,n=len(part),
                                **{k:mean(x[k] for x in part) for k in part[0] if k.endswith('_pp')},
                                **{k:sum(x[k] for x in part) for k in part[0] if k.endswith('_net')},
                                val_wins=sum(x['val_hits_net']>0 for x in part),
                                val_ties=sum(x['val_hits_net']==0 for x in part)))
    save('MEANS',means)
    save('SUMMARY',summary)
    return summary


def gate(summary):
    overall = {x['contrast']:x for x in by(summary,seed='all')}
    m = overall['JW']
    seeds = sum(single(summary,seed=s,contrast='JW')['val_hits_pp']>0. for s in SEEDS)
    adds = m['val_hits_pp']>0. and m['val_hits_net']>0 and seeds>=2
    qualifies = {name:overall['J'+name]['val_hits_pp']>0. for name in 'ERKGD'}
    safe = all(overall[q][k]>=-.10-1.e-12 for k in ('old_hits_pp','old_within_pp') for q in ('JE','JW'))
    advance = adds and safe and all(qualifies.values())
    out = dict(positive_seeds_vs_W=seeds,increment_vs_W=int(adds),
               **{'beats_'+m:int(v) for m,v in qualifies.items()},old_safe=int(safe),
               advance_long=int(advance))
    save('GATE',[out])
    print('paired',[(k,round(r['val_hits_pp'],5),r['val_hits_net'],round(r['all_seen_pp'],5)) for k,r in overall.items()])
    print('gate',out)


if __name__=='__main__':
    if 'RUN_DIR' in os.environ:
        collect(Path(os.environ['RUN_DIR']))
    verify()
    gate(compare(audit()))
