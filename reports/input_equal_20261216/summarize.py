"""Recompute frozen gates from aggregate CSV files. No model or dataset required."""
import csv
import math
import os
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = Path(os.environ.get('RUN_DIR',HERE))
ARMS = 'EWPX'
SEEDS = (0,1,2)
POINTS = [(s,t) for s in SEEDS for t in (4,7,9)]
avg = statistics.mean


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name,rows):
    assert rows and all(row.keys()==rows[0].keys() for row in rows)
    for r in rows:
        for v in r.values():
            if isinstance(v,float):
                assert math.isfinite(v)
    with (HERE/(name+'.csv')).open('w',newline='') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def select(rows,**keys):
    return [r for r in rows if all(str(r[k])==str(v) for k,v in keys.items())]


def total(rows,k):
    return math.fsum(float(r[k]) for r in rows)


def lump(rows):
    counts = ('matrices','nonzero','full_rank','product_fallback')
    cols = ('step_target_sum','step_actual_sum','angle_sum_deg','fit_loss','val_loss','val_proposal_energy')
    assert rows
    x = {k:int(total(rows,k)) for k in counts}
    x.update({k:total(rows,k) for k in cols})
    x['angle_deg'] = x['angle_sum_deg']/x['nonzero']
    x['max_norm_error'] = max(float(r['max_norm_error']) for r in rows)
    x['max_gram_defect'] = max(float(r['max_gram_defect']) for r in rows)
    x['val_error_per_unit'] = x['val_loss']/x['val_proposal_energy']
    return x


def assemble(paired):
    # For a new experiment directory. Public CSVs can also be audited directly.
    checks,stages,clients,shadow,blocks,writes,restore = [],[],[],[],[],[],[]
    for phase in range(1,3 if paired else 2):
        for seed in SEEDS:
            checks += read(RUN/f'end_{phase}_{seed}.csv')
            restore += read(RUN/f'restore_{phase}_{seed}.csv')
    for s,t in POINTS:
        shadow += read(RUN/f'steps_{s}_{t}_E.csv')
        details = read(RUN/f'blocks_{s}_{t}_E.csv')
        for a in ARMS:
            part = select(details,arm=a)
            for layer in range(12):
                for qv in 'QV':
                    rows = select(part,layer=layer,block=qv)
                    assert len(rows)==10
                    blocks.append(dict(seed=s,stage=t,arm=a,layer=layer,block=qv,**lump(rows)))
        if paired:
            for a in ARMS[1:]:
                writes += read(RUN/f'steps_{s}_{t}_{a}.csv')
            stages += read(RUN/f'scores_{s}_{t}.csv')
            clients += read(RUN/f'val_{s}_{t}.csv')
    write('RESTORE',restore)
    write('CHECKS',checks)
    write('SHADOW_CLIENT',shadow)
    write('SHADOW_BLOCK',blocks)
    if paired:
        write('PER_STAGE',stages)
        write('CLIENTS',clients)
        write('WRITES',writes)


def verify(paired):
    checks = read(HERE/'CHECKS.csv')
    restore = read(HERE/'RESTORE.csv')
    assert len(checks)==(6 if paired else 3) and len(restore)==9*len(checks)
    for phase in range(1,3 if paired else 2):
        for s in SEEDS:
            c, = select(checks,phase=phase,seed=s)
            for k in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'):
                assert 0<=float(c[k])<=1e-5
            if phase==1:
                assert int(c['test_loaded'])==0
            z = select(restore,phase=phase,seed=s)
            assert sorted(int(r['stage']) for r in z)==list(range(2,11))
            assert all(0<=float(r[k])<=1e-5 for r in z for k in ('max_abs_reference','max_projector'))


def shadow_check():
    client = read(HERE/'SHADOW_CLIENT.csv')
    block = read(HERE/'SHADOW_BLOCK.csv')
    assert len(client)==360 and len(block)==864
    combined = []
    for s,t in POINTS:
        for a in ARMS:
            key = dict(seed=s,stage=t,arm=a)
            cells = select(client,**key)
            assert sorted(int(r['slot']) for r in cells)==list(range(10))
            assert sorted(int(r['other_slot']) for r in cells)==list(range(10))
            assert all(r['slot']!=r['other_slot'] and r['trajectory']=='E' for r in cells)
            assert all(int(r['support'])*5==int(r['visits']) and
                       ((int(r['support'])+15)//16)*5==int(r['steps']) for r in cells)
            data = lump(cells)
            assert data['matrices']==24*int(total(cells,'steps'))
            pieces = select(block,**key)
            assert {(int(r['layer']),r['block']) for r in pieces}=={(l,b) for l in range(12) for b in 'QV'}
            for k in ('fit_loss','val_loss','matrices','nonzero','full_rank','product_fallback'):
                assert math.isclose(total(pieces,k),data[k],rel_tol=1e-9,abs_tol=1e-11)
            if a=='E':
                ref = data
            assert math.isclose(data['step_target_sum'],ref['step_target_sum'])
            combined.append(dict(**key,support=int(total(cells,'support')),val=int(total(cells,'val')),
                                 steps=int(total(cells,'steps')),**data,
                                 fit_reduction_pct=100*(1-data['fit_loss']/ref['fit_loss']),
                                 val_reduction_pct=100*(1-data['val_loss']/ref['val_loss'])))
    write('SHADOW_STAGE',combined)
    summary = []
    for a in ARMS:
        data = select(combined,arm=a)
        base = select(combined,arm='E')
        rows = select(client,arm=a)
        ref = select(client,arm='E')
        assert [(r['seed'],r['stage'],r['slot']) for r in rows]==[(r['seed'],r['stage'],r['slot']) for r in ref]
        summary.append(dict(arm=a,points=len(data),steps=int(total(data,'steps')),**lump(data),
                      fit_reduction_pct=avg(x['fit_reduction_pct'] for x in data),
                      val_reduction_pct=avg(x['val_reduction_pct'] for x in data),
                      val_total_reduction_pct=100*(1-total(data,'val_loss')/total(base,'val_loss')),
                      val_better_points=sum(x['val_reduction_pct']>0 for x in data),
                      val_better_clients=sum(float(x['val_loss'])<float(y['val_loss']) for x,y in zip(rows,ref,strict=True))))
    write('SHADOW_SUMMARY',summary)
    e,w,p,x = summary
    for r in summary:
        print('same proposal',r['arm'],'held-out reduction %',r['val_reduction_pct'],'wins',r['val_better_points'])
    return dict(shadow_pass=int(w['val_reduction_pct']>0 and w['val_better_points']>=5),
                shadow_owner_beats_controls=int(w['val_reduction_pct']>max(p['val_reduction_pct'],x['val_reduction_pct'])))


def rates(row):
    data = dict(all_seen=100*int(row['hits'])/int(row['samples']))
    for name in ('val','old','new'):
        n = int(row[name+'_n'])
        for k in ('hits','within','stolen','cross'):
            data[name+'_'+k] = 100*int(row[name+'_'+k])/n
    return data


def paired_check():
    stages = read(HERE/'PER_STAGE.csv')
    clients = read(HERE/'CLIENTS.csv')
    writes = read(HERE/'WRITES.csv')
    e = select(read(HERE/'SHADOW_CLIENT.csv'),arm='E')
    assert (len(stages),len(clients),len(writes),len(e))==(36,360,270,90)
    contrasts,steps = [],[]
    for s,t in POINTS:
        index = dict(seed=s,stage=t)
        for a in ARMS:
            r, = select(stages,**index,arm=a)
            base, = select(stages,**index,arm='E')
            subset = select(clients,**index,arm=a)
            assert sorted(int(x['slot']) for x in subset)==list(range(10))
            assert int(r['old_n'])+int(r['new_n'])==int(r['samples'])
            assert int(r['old_hits'])+int(r['new_hits'])==int(r['hits'])
            batch = select(e+writes,**index,arm=a)
            assert all(x['trajectory']==a for x in batch) and len(batch)==10
            for x in subset:
                k = x['slot']
                c, = select(clients,**index,arm='E',slot=k)
                z, = select(batch,slot=k)
                ctrl, = select(e,**index,slot=k)
                assert x['n']==z['val'] and x['support']==z['support']
                assert int(x['hits'])-int(c['hits'])==int(x['won'])-int(x['lost'])
                for field in ('support','val','steps','visits','matrices','other_slot'):
                    assert z[field]==ctrl[field]
            for k in ('n','hits','within','stolen','cross','won','lost','within_won','within_lost'):
                assert total(subset,k)==int(r['val_'+k])
            for group in ('val','old','new'):
                n,h,w,st,c,win,loss,ww,wl = [int(r[group+'_'+k]) for k in
                        ('n','hits','within','stolen','cross','won','lost','within_won','within_lost')]
                assert n==int(base[group+'_n']) and 0<=h<=w<=n and w-h==st and st<=c<=n
                assert h-int(base[group+'_hits'])==win-loss and w-int(base[group+'_within'])==ww-wl
            steps.append(dict(**index,arm=a,**{k:int(total(batch,k)) for k in ('steps','matrices','nonzero','full_rank','product_fallback')},
                              **{k:total(batch,k) for k in ('step_target_sum','step_actual_sum')},
                              **{k:max(float(x[k]) for x in batch) for k in ('max_norm_error','max_gram_defect')},
                              angle_deg=total(batch,'angle_sum_deg')/total(batch,'nonzero')))
        for a,b in (('W','E'),('W','P'),('W','X'),('P','E'),('X','E')):
            x, = select(stages,**index,arm=a)
            y, = select(stages,**index,arm=b)
            rx,ry = rates(x),rates(y)
            delta = {k+'_pp':rx[k]-ry[k] for k in rx}
            net = {k+'_net':int(x[k])-int(y[k]) for k in ('hits','val_hits','old_hits','new_hits','val_within','val_stolen')}
            contrasts.append(dict(**index,arm=a,ref=b,**delta,**net))
    write('STEPS',steps)
    write('PAIRS',contrasts)
    comparison = []
    for a,b in (('W','E'),('W','P'),('W','X'),('P','E'),('X','E')):
        z = select(contrasts,arm=a,ref=b)
        for seed in (*SEEDS,'all'):
            points = z if seed=='all' else select(z,seed=seed)
            comparison.append(dict(arm=a,ref=b,seed=seed,points=len(points),
                    **{k:avg(x[k] for x in points) for k in points[0] if k.endswith('_pp')},
                    **{k:sum(x[k] for x in points) for k in points[0] if k.endswith('_net')},
                    val_wins=sum(x['val_hits_pp']>0 for x in points),
                    val_ties=sum(x['val_hits_pp']==0 for x in points),
                    old_wins=sum(x['old_hits_pp']>0 for x in points)))
    write('SUMMARY',comparison)
    a,b,c,*_ = select(comparison,seed='all')
    s = [x for x in select(comparison,arm='W',ref='E') if x['seed']!='all']
    v = a['val_hits_pp']>0 and a['val_hits_net']>0 and sum(x['val_hits_pp']>0 for x in s)>=2
    o = min(a['old_hits_pp'],a['old_within_pp'])>=-.1-1e-12
    u = b['val_hits_pp']>0 and c['val_hits_pp']>0
    print('classification',a)
    return dict(v_gain_pass=int(v),old_safety_pass=int(o),v_owner_pass=int(u),advance_server=int(v and o and u))


if __name__=='__main__':
    if 'RUN_DIR' in os.environ:
        paired = (RUN/'scores_0_4.csv').exists()
        assemble(paired)
    else:
        paired = (HERE/'PER_STAGE.csv').exists()
    verify(paired)
    result = shadow_check()
    if paired:
        assert result['shadow_pass']
        result.update(paired_check())
    write('GATE',[result])
    print(result)
