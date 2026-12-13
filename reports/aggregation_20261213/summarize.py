"""Recompute the predeclared paired analyses from the released client summaries.

No model, environment override, external data or network access is needed.
Run in the report directory without flags, or specify --raw and --output for import.
"""
import argparse
import csv
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
EPS = 1.e-9
POINTS = tuple(product((0,1),(2,5,10)))
CANDIDATES = ('fedavg','regression','mean','joint','shuffled')
ALL = ('start','local',*CANDIDATES)
CONTROLS = ('fedavg','shuffled','mean','regression')
COUNTS = ('hits','within','new_to_old','stolen','learned','learn_lost','learn_lost_old',
          'learn_kept','learn_extra_lost','learn_rescued','learn_rescued_old',
          'local_lost','local_lost_old','local_lost_inside','local_recovered',
          'fed_rescued','fed_rescued_old','fed_new_loss','fed_new_loss_old',
          'fed_rescued_local','fed_changed','local_lost_stolen','start_gain','start_loss')
SHAPES = dict(zip(POINTS,[(1616,522,517),(1499,485,479),(1260,400,398),
                          (1616,522,517),(1502,483,478),(1255,407,396)]))
INTEGERS = set(COUNTS).union(('seed','stage','slot','fit','query','val','steps','visits','tokens','tracked'))


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write(output, name, rows):
    assert rows
    with (output/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for row in rows:
            assert row.keys()==rows[0].keys()
            w.writerow(row)


def typed(row):
    out={}
    for key,value in row.items():
        if key in ('arm','status'):
            out[key]=value
        elif value=='':
            out[key]=None
        else:
            out[key]=int(value) if key in INTEGERS else float(value)
            assert math.isfinite(out[key])
    return out


def close(a,b):
    assert math.isclose(a,b,rel_tol=1.e-9,abs_tol=1.e-12),(a,b)


def wins(x):
    return sum(v>EPS for v in x)


def validate(block,check):
    assert len(block)==len(ALL)*10
    assert len(check)==len(CANDIDATES)
    by={(r['arm'],r['slot']):r for r in block}
    assert set(by)==set(product(ALL,range(10)))
    seed,t=block[0]['seed'],block[0]['stage']
    assert all((r['seed'],r['stage'])==(seed,t) for r in block+check)
    assert set(r['arm'] for r in check)==set(CANDIDATES)
    base=[by['fedavg',i] for i in range(10)]
    assert tuple(sum(r[x] for r in base) for x in ('fit','query','val'))==SHAPES[seed,t]
    close(sum(r['weight'] for r in base),1)
    n=sum(r['fit']+r['query'] for r in base)
    assert sum(r['tracked'] for r in base)==1 and min(base,key=lambda r:r['q_gain'])['tracked']
    for r in block:
        k=r['slot']
        f,l,s=by['fedavg',k],by['local',k],by['start',k]
        for x in ('q_gain','visits','steps','learned','weight','fit','query','tracked','val','tokens'):
            assert r[x]==f[x]
        size=r['fit']+r['query']
        assert r['visits']==5*size and r['steps']==5*((size+15)//16)
        close(r['weight'],size/n)
        assert all(0<=r[x]<=r['val'] for x in COUNTS)
        assert r['within']-r['hits']==r['stolen']<=r['new_to_old']
        assert r['hits']+r['new_to_old']<=r['val']
        assert r['hits']-s['hits']==r['start_gain']-r['start_loss']
        assert r['hits']-f['hits']==r['fed_rescued']-r['fed_new_loss']
        assert r['hits']-l['hits']==r['local_recovered']-r['local_lost']
        assert r['local_lost']==r['local_lost_inside']+r['local_lost_stolen']
        assert r['local_lost_stolen']<=r['local_lost_old']<=r['local_lost']
        assert r['learned']==l['start_gain']==r['learn_lost']+r['learn_kept']
        assert r['learn_rescued']<=f['learn_lost']
        assert r['learn_kept']==f['learn_kept']+r['learn_rescued']-r['learn_extra_lost']
        assert r['learn_lost_old']<=r['learn_lost']<=r['local_lost']
        assert r['fed_rescued']+r['fed_new_loss']<=r['fed_changed']
        close(r['R'],s['loss']-r['loss'])
        close(r['vs_fed'],r['R']-f['R'])
        close(r['vs_local'],r['R']-l['R'])
        if r['arm'] in CANDIDATES:
            for m in ('fit','val'):
                close(r['gain_'+m],f['error_'+m]-r['error_'+m])
    for c in check:
        arm=c['arm']
        assert c['n']==sum(r['steps'] for r in base) and c['matrices']==c['n']*24
        assert c['visits']==sum(r['visits'] for r in base) and c['test_images']==0
        assert c['archive_loss_max_abs']<=1.e-7
        assert max(c['max_abs_reference'],c['max_projector'])<=1.e-5
        if arm in ('mean','joint','shuffled'):
            assert max(c['gram_rel'],c['cross_rel'])<=1.e-5
            assert (c['status']=='selected')==(c['fallback']==0)
            if c['fallback']:
                assert all(by[arm,k]['fed_changed']==0 and by[arm,k]['vs_fed']==0 for k in range(10))
            else:
                close(sum(by[arm,k]['dual'] for k in range(10)),1)
                assert abs(c['gap'])<=1e-5
        for a,b in (('train','fit'),('valid','val')):
            for k,m in (('weighted','error'),('gain','gain')):
                close(c[a+'_'+k],sum(r['weight']*by[arm,r['slot']][m+'_'+b] for r in base))
            close(c[a+'_minimum_gain'],min(by[arm,i]['gain_'+b] for i in range(10)))
            close(c[a+'_signal']-c[a+'_cost'],c[a+'_fp64_base']-c[a+'_weighted'])
    return by


def summarize(by, cutoff):
    ids=[i for i in range(10) if by['fedavg',i]['val']>=cutoff]
    ref=[by['fedavg',i] for i in ids]
    denom=sum(r['weight'] for r in ref)
    assert len(ids)>=2 and denom>0
    q=min(ids,key=lambda i:by['fedavg',i]['q_gain'])
    f=min(ids,key=lambda i:by['fedavg',i]['R'])
    harm=min(ids,key=lambda i:by['fedavg',i]['vs_local'])
    key=dict(seed=ref[0]['seed'],stage=ref[0]['stage'],min_val=cutoff)
    points=[]
    for arm in ALL:
        rows=[by[arm,i] for i in ids]
        def w(field):
            return sum(r['weight']*r[field] for r in rows)/denom
        n=sum(r['val'] for r in rows)
        lo=sorted(rows,key=lambda r:r['R'])
        acc=min(rows,key=lambda r:r['hits']/r['val'])
        delta=min(rows,key=lambda r:r['vs_fed'])
        point=dict(**key,arm=arm,clients=len(ids),n=n,R=w('R'),loss=w('loss'),within_ce=w('within_ce'),
                   min_R=lo[0]['R'],min_slot=lo[0]['slot'],min_n=lo[0]['val'],
                   bottom2_R=fmean(x['R'] for x in lo[:2]),
                   acc_min=100*acc['hits']/acc['val'],acc_slot=acc['slot'],acc_n=acc['val'],
                   q_slot=q,q_R=by[arm,q]['R'],fed_slot=f,fed_R=by[arm,f]['R'],
                   harm_slot=harm,harm_R=by[arm,harm]['R'],
                   min_delta=delta['vs_fed'],delta_slot=delta['slot'],
                   improved=wins(r['vs_fed'] for r in rows),
                   declined=wins(-r['vs_fed'] for r in rows))
        for field in COUNTS:
            point[field]=sum(r[field] for r in rows)
        for field in ('hits','within','new_to_old','stolen'):
            point[field+'_pct']=100*point[field]/n
        point['learn_loss_pct']=100*point['learn_lost']/point['learned'] if point['learned'] else None
        lost=sum(r['learn_lost'] for r in ref)
        point['rescue_pct']=100*point['learn_rescued']/lost if lost else None
        for m in ('fit','val'):
            vals={x:None for x in ('error','gain','gain_pct','min_gain','min_gain_slot','up','down')}
            if arm in CANDIDATES:
                baseline=sum(r['weight']*r['error_'+m] for r in ref)/denom
                low=min(rows,key=lambda r:r['gain_'+m])
                vals=dict(error=w('error_'+m),gain=w('gain_'+m),gain_pct=100*w('gain_'+m)/baseline,
                          min_gain=low['gain_'+m],min_gain_slot=low['slot'],
                          up=wins(r['gain_'+m] for r in rows),down=wins(-r['gain_'+m] for r in rows))
            point.update({m+'_'+k:v for k,v in vals.items()})
        points.append(point)
    return points


def compare(points):
    by={r['arm']:r for r in points}
    pairs=[]
    for arm,control in [('local','fedavg'),*(('joint',c) for c in CONTROLS)]:
        a,b=by[arm],by[control]
        common=dict(seed=a['seed'],stage=a['stage'],min_val=a['min_val'],treatment=arm,control=control)
        delta={x:a[x]-b[x] for x in ('R','min_R','bottom2_R','q_R','fed_R','harm_R','hits','within',
                                      'stolen','new_to_old','hits_pct','within_pct','stolen_pct','new_to_old_pct')}
        for m in ('fit','val'):
            delta[m+'_gain']=b[m+'_error']-a[m+'_error'] if arm!='local' else None
        pairs.append(dict(**common,**delta))
    return pairs


def screen(pairs,cutoff):
    groups=defaultdict(list)
    for r in pairs:
        if r['min_val']==cutoff:
            groups[r['treatment'],r['control']].append(r)
    def dif(a,b,x):
        g=groups[a,b]
        assert [(r['seed'],r['stage']) for r in g]==list(POINTS)
        return [r[x] for r in g]
    def vs(b,x):
        return dif('joint',b,x)
    output=[]
    def add(gate,metric,control,values,rule):
        mean=fmean(values)
        ok={'4/6':wins(values)>=4,'positive':mean>EPS,'nonnegative':mean>=-EPS}[rule]
        output.append(dict(min_val=cutoff,gate=gate,metric=metric,control=control,requirement=rule,
                          up=wins(values),down=wins(-v for v in values),mean=mean,passed=int(ok)))
    for rule in ('4/6','positive'):
        add('A','local R advantage','fedavg',dif('local','fedavg','R'),rule)
    joint=[vs(c,m) for c in ('fedavg','shuffled') for m in ('val_gain','R')]
    add('B','simultaneous wins','fedavg+shuffled',
        [int(min(v)>EPS) for v in zip(*joint,strict=True)],'4/6')
    for c in ('fedavg','shuffled'):
        for m in ('val_gain','R'):
            add('B',m,c,vs(c,m),'positive')
    for c in ('fedavg','mean'):
        add('C','min_R',c,vs(c,'min_R'),'4/6')
        for m in ('min_R','q_R'):
            add('C',m,c,vs(c,m),'nonnegative')
    for m in ('R','min_R','hits_pct'):
        add('D',m,'regression',vs('regression',m),'nonnegative')
    return output


def pooled(points,cutoff,arm):
    values=[r for r in points if r['min_val']==cutoff and r['arm']==arm]
    assert [(r['seed'],r['stage']) for r in values]==list(POINTS)
    keys=('R','loss','within_ce','min_R','bottom2_R','acc_min','q_R','fed_R','harm_R','min_delta',
          'hits_pct','within_pct','stolen_pct','new_to_old_pct','fit_gain_pct','val_gain_pct',
          'fit_min_gain','val_min_gain')
    out=dict(min_val=cutoff,arm=arm)
    for k in keys:
        out[k]=fmean(r[k] for r in values) if all(r[k] is not None for r in values) else None
    for k in ('clients','n','improved','declined','val_up','val_down','fit_up','fit_down',*COUNTS):
        out[k]=sum(r[k] for r in values) if all(r[k] is not None for r in values) else None
    return out


def trace(by,group):
    """Keep identity-matched clients separate from the order statistics."""
    pt={x['arm']:x for x in group}
    f=pt['fedavg']
    meta={k:f[k] for k in ('seed','stage','min_val')}
    tracked=[]
    for role,slot in [('fixed_Q',f['q_slot']),('worst_fedavg',f['fed_slot']),
                      ('largest_local_gap',f['harm_slot']),('worst_joint',pt['joint']['min_slot']),
                      ('lowest_response_gain',pt['joint']['val_min_gain_slot']),
                      ('lowest_R_change',pt['joint']['delta_slot'])]:
        base=by['fedavg',slot]
        row=dict(**meta,role=role,slot=slot,val=base['val'],weight=base['weight'],q_gain=base['q_gain'])
        for arm in ALL:
            record=by[arm,slot]
            for field in ('R','hits','within','new_to_old','stolen','gain_val'):
                row[arm+'_'+field]=record[field]
        tracked.append(row)
    study=dict(**meta,clients=f['clients'],val=f['n'])
    for arm in ('start','local','fedavg'):
        for field in ('hits','within','stolen','new_to_old','loss','within_ce'):
            study[arm+'_'+field]=pt[arm][field]
    for field in ('local_lost','local_recovered','local_lost_old','local_lost_inside','local_lost_stolen',
                  'learned','learn_kept','learn_lost','learn_lost_old','learn_loss_pct'):
        study[field]=f[field]
    for arm in CANDIDATES[1:]:
        for field in ('learn_rescued','learn_extra_lost','learn_rescued_old','fed_rescued','fed_new_loss'):
            study[arm+'_'+field]=pt[arm][field]
    return tracked,study


def results(output,raw):
    output.mkdir(parents=True,exist_ok=True)
    tables={}
    for kind,parts in [('clients',[f'{s}_{t:02d}' for s,t in POINTS]),
                       ('check',[f'{s}_{t:02d}' for s,t in POINTS]),('end',['0','1'])]:
        name=kind.upper()+'.csv'
        data=(sum((read(raw/(kind+'_'+k+'.csv')) for k in parts),[]) if raw else read(ROOT/name))
        if raw or output!=ROOT:
            write(output,name,data)
        tables[kind]=[typed(row) for row in data]
    assert len(tables['clients'])==420 and len(tables['check'])==30
    end=tables['end']
    assert [r['seed'] for r in end]==[0,1]
    for r in end:
        assert r['test_loaded']==0 and r['train_loaded']>0
        assert max(r[k] for k in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'))<=1.e-5
    points,pairs,tracked,local=[],[],[],[]
    for seed,t in POINTS:
        def match(name):
            return [r for r in tables[name] if (r['seed'],r['stage'])==(seed,t)]
        by=validate(match('clients'),match('check'))
        for cutoff in (1,10):
            group=summarize(by,cutoff)
            points.extend(group)
            pairs.extend(compare(group))
            identities,study=trace(by,group)
            tracked.extend(identities)
            local.append(study)
    pooled_rows=[pooled(points,c,a) for c in (1,10) for a in ALL]
    gate=screen(pairs,1)+screen(pairs,10)
    for name,rows in (('BY_POINT',points),('PAIRS',pairs),('SUMMARY',pooled_rows),('SCREEN',gate),
                      ('WORST',tracked),('LOCAL',local)):
        write(output,name+'.csv',rows)
    for cutoff in (1,10):
        passed={g:all(r['passed'] for r in gate if r['gate']==g and r['min_val']==cutoff) for g in 'ABCD'}
        print('V >=',cutoff,passed,'all',all(passed.values()))
    print('Validated',len(tables['clients']),'observations',len(tables['check']),'aggregations')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT)
    args=parser.parse_args()
    results(args.output.resolve(),args.raw)
