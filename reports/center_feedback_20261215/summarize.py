"""Recalculate all accuracy, utility and gate decisions from client tables."""
import csv
from pathlib import Path
from statistics import mean
import sys

BASE=Path(__file__).resolve().parent
NAMES=('geometry','bounds','lock','check','clients','end')
ARMS=('start','F','D','H','Z','L','S','W','R')
HEADS=('frozen','rebuilt')


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(path,rows):
    assert rows
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(src=BASE,out=BASE,partial=False):
    out.mkdir(exist_ok=True,parents=True)
    data={}
    for tag in NAMES:
        name=tag.upper()+'.csv'
        if (src/name).exists():
            data[tag]=read(src/name)
        else:
            data[tag]=[r for f in sorted(src.glob(tag+'_*.csv')) for r in read(f)]
            if data[tag]:
                write(out/name,data[tag])
    def index(row):
        return int(row['seed']),int(row['stage'])
    keys=sorted(set(map(index,data['clients'])))
    assert keys
    if not partial:
        assert keys==[(s,t) for s in (0,1) for t in (2,5,10)]
        assert sorted(int(r['seed']) for r in data['end'])==[0,1]
    for r in data['end']:
        assert int(r['test_loaded'])==int(r['train_steps'])==0
        assert max(float(r[m]) for m in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'))<=1.e-5
    points,pairs,diagnostics=[],[],[]
    for i,t in keys:
        def block(name):
            return [r for r in data[name] if index(r)==(i,t)]
        c={(r['arm'],r['head'],int(r['slot'])):r for r in block('clients')}
        assert len(c)==len(block('clients'))==180
        check,=block('check')
        assert int(check['test_loaded'])==int(check['train_steps'])==0
        for key,limit in [('map_row_error',1.e-8),('translation_error',1.e-7),('difference_error',1.e-5),
                          ('current_error',1.e-6),('compact_error',1.e-7),('zero_error',1.e-5),
                          ('pool_error',1.e-4),('ref_error',1.e-7)]:
            assert float(check[key])<limit
        g={r['arm']:r for r in block('geometry')}
        b={r['arm']:r for r in block('bounds')}
        locks={r['arm']:r for r in block('lock')}
        assert len(g)==len(locks)==9 and len(b)==7
        for a in ARMS:
            assert int(locks[a]['test_loaded'])==0 and float(locks[a]['center_error'])<1.e-5
            assert max(float(g[a][k]) for k in ('op_ratio','norm_ratio'))<=1+1.e-5
            if a in b:
                assert -1.e-5<=float(b[a]['deploy_gap']) and float(b[a]['matrix_error'])<=1.e-5
                assert abs(float(b[a]['upper'])-float(b[a]['deployed'])-float(b[a]['deploy_gap']))<1.e-8
            for h in HEADS:
                row=dict(seed=i,stage=t,arm=a,head=h)
                for group in ('q','v'):
                    prefix=group+'_'
                    def vs(arm,key):
                        return [int(c[arm,h,k][prefix+key]) for k in range(10)]
                    ns=vs(a,'n')
                    assert ns==vs('F','n') and min(ns)>0
                    num=sum(ns)
                    for name in ('n','hits','within','stolen','cross','kept','start_gained','start_lost',
                                 'fed_gained','fed_lost'):
                        row[prefix+name]=sum(vs(a,name))
                    hits=row[prefix+'hits']
                    assert hits==row[prefix+'within']-row[prefix+'stolen']
                    assert hits==row[prefix+'kept']+row[prefix+'start_gained']
                    assert hits-sum(vs('F','hits'))==row[prefix+'fed_gained']-row[prefix+'fed_lost']
                    for name in ('hits','within','stolen','cross'):
                        row[prefix+('acc' if name=='hits' else name+'_pct')]=100*row[prefix+name]/num
                    for label in ('margin','loss','utility','mean_distance'):
                        row[prefix+label]=(sum(n*float(c[a,h,k][prefix+label]) for k,n in enumerate(ns))/num
                                           if h=='rebuilt' or label in ('margin','loss') else None)
                if h=='rebuilt':
                    assert abs(row['q_utility']-float(locks[a]['q_u']))<1.e-7
                    assert row['q_hits']==int(locks[a]['q_hits'])
                points.append(row)
        lookup={(p['head'],p['arm']):p for p in points if (p['seed'],p['stage'])==(i,t)}
        for a in ARMS:
            def change(field):
                return lookup['rebuilt',a][field]-lookup['rebuilt','start'][field]
            diagnostics.append(dict(seed=i,stage=t,arm=a,predicted=float(g[a]['gain_H']),
                q_gain=change('q_utility'),v_gain=change('v_utility'),q_hits=change('q_hits'),
                v_hits=change('v_hits'),v_internal=change('v_within'),v_competition=-change('v_stolen')))
        for h in HEADS:
            for z in ARMS:
                if z=='H':
                    continue
                def gap(k):
                    return lookup[h,'H'][k]-lookup[h,z][k]
                row=dict(seed=i,stage=t,head=h,reference=z)
                for k in ('q_acc','v_acc','v_within_pct','v_stolen_pct','v_hits','v_within','v_stolen',
                          'v_margin','v_loss','q_utility','v_utility'):
                    row[k]=gap(k) if lookup[h,'H'][k] is not None else None
                client=[int(c['H',h,k]['v_hits'])-int(c[z,h,k]['v_hits']) for k in range(10)]
                assert sum(client)==row['v_hits']==row['v_within']-row['v_stolen']
                row.update(client_wins=sum(x>0 for x in client),client_ties=client.count(0),
                           client_losses=sum(x<0 for x in client))
                pairs.append(row)
    write(out/'POINTS.csv',points)
    write(out/'PAIR.csv',pairs)
    write(out/'ESTIMATE.csv',diagnostics)
    contrasts=[]
    for h in HEADS:
        for z in ARMS:
            rows=[r for r in pairs if (r['head'],r['reference'])==(h,z)]
            if not rows:
                continue
            def avg(key):
                return mean(r[key] for r in rows) if rows[0][key] is not None else None
            line=dict(head=h,arm='H',reference=z,v_wins=sum(r['v_acc']>0 for r in rows),
                      v_ties=sum(r['v_acc']==0 for r in rows))
            for label in ('q_acc','v_acc','v_within_pct','v_stolen_pct','v_margin','v_loss','q_utility','v_utility'):
                line[label]=avg(label)
            for k in ('v_hits','v_within','v_stolen','client_wins','client_ties','client_losses'):
                line[k]=sum(r[k] for r in rows)
            for seed in (0,1):
                subset=[r['v_acc'] for r in rows if r['seed']==seed]
                line[f'seed{seed}']=mean(subset) if subset else None
            contrasts.append(line)
    write(out/'CONTRASTS.csv',contrasts)
    print('verified',len(keys),'points',len(data['clients']),'client records')
    if partial:
        return
    gate=[]
    def criterion(section,metric,value,threshold,strict=False):
        ok=value>threshold if strict else value>=threshold
        gate.append(dict(section=section,metric=metric,value=value,
                         rule='>' if strict else '>=',threshold=threshold,passed=int(ok)))
    x={r['reference']:r for r in contrasts if r['head']=='rebuilt'}
    for col,limit in [('v_acc',.30),('v_wins',4),('seed0',0),('seed1',0),('v_within_pct',0)]:
        criterion('performance','vs_F_'+col,x['F'][col],limit,col.startswith('seed'))
    criterion('performance','vs_D',x['D']['v_acc'],-.15)
    for arm in ('Z','L','S','W','R'):
        simple=arm in ('W','R')
        criterion(arm,'v_acc',x[arm]['v_acc'],0 if simple else .15,simple)
        criterion(arm,'wins',x[arm]['v_wins'],4)
    criterion('coupling','cos_H_L_below_095',sum(float(r['cos_H_L'])<.95 for r in data['check']),4)
    # The accuracy/attribution criteria are distinct from numerical diagnostics.
    write(out/'GATE.csv',gate)
    for key in dict.fromkeys(r['section'] for r in gate):
        print(key,all(r['passed'] for r in gate if r['section']==key))
    print('main arm maximum gap',max(float(r['deploy_gap']) for r in data['bounds'] if r['arm']=='H'))
    print('eligible for a separate safety check',all(r['passed'] for r in gate if r['section'] not in ('R','W')))


if __name__=='__main__':
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else BASE,
              Path(sys.argv[2]) if len(sys.argv)>2 else BASE,'--partial' in sys.argv[3:])
