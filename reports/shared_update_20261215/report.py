"""Aggregate the privacy-filtered CSVs. No feature cache or training environment needed."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

BASE=Path(__file__).resolve().parent
ARMS=('start','F','W','R0','J0','R','J','M','S','N','I','L','K')
HEADS=('frozen','rebuilt')
NAMES=('bounds','geometry','pred','dual','lock','clients','flow','check','end')
SIZES={2:(543,716),5:(2498,620),10:(5529,471)}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path,records):
    if not records:
        raise ValueError(path)
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        wr.writeheader()
        wr.writerows(records)


def load(src,out,partial=False):
    bundle={}
    for name in NAMES:
        if (src/(name.upper()+'.csv')).is_file():
            rows=read(src/(name.upper()+'.csv'))
        else:
            rows=[row for f in sorted(src.glob(name+'_*.csv')) for row in read(f)]
            if rows:
                write(out/(name.upper()+'.csv'),rows)
        bundle[name]=rows
    keys=sorted(set((int(r['seed']),int(r['stage'])) for r in bundle['clients']))
    assert keys
    if not partial:
        assert keys==[(i,t) for i in range(2) for t in SIZES]
        assert len(bundle['end'])==2 and {int(r['seed']) for r in bundle['end']}=={0,1}
    for row in bundle['end']:
        assert int(row['train_steps'])==0
        assert max(float(row[k]) for k in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'))<=1e-5
    return keys,bundle


def rho(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return float('nan')
    return np.corrcoef(rankdata(x),rankdata(y))[0,1]


def summarize(src,out=BASE,partial=False):
    out.mkdir(exist_ok=True,parents=True)
    keys,bundle=load(src,out,partial)
    cert,ranking,points,weak,pairs=[],[],[],[],[]
    for seed,t in keys:
        def get(name):
            return [r for r in bundle[name] if int(r['seed'])==seed and int(r['stage'])==t]
        def record(**kw):
            return dict(seed=seed,stage=t,**kw)
        c={(r['head'],r['arm'],int(r['slot'])):r for r in get('clients')}
        p={(r['arm'],int(r['slot'])):r for r in get('pred')}
        bd={r['arm']:r for r in get('bounds')}
        geom={r['arm']:r for r in get('geometry')}
        dual={(r['arm'],int(r['slot'])):r for r in get('dual')}
        flow={(r['arm'],int(r['slot'])):r for r in get('flow')}
        assert len(c)==len(get('clients'))==260 and len(p)==len(flow)==130
        assert len(get('check'))==13 and len(bd)==7 and len(dual)==70
        assert all(float(x['ref_loss_max_abs'])<=1e-7 and int(x['train_steps'])==0 for x in get('check'))
        assert len(get('lock'))==26
        def actual(h,a,col):
            return np.array([float(c[h,a,k][col]) for k in range(10)])
        def pred(a,col='pred_margin'):
            return np.array([float(p[a,k][col]) for k in range(10)])
        for row in get('lock'):
            assert int(row['read_test'])==0 and int(row['q_hits'])==actual(row['head'],row['arm'],'q_hits').sum()
        for a in ARMS:
            assert abs(pred(a,'fraction').min()-float(geom[a]['worst_fraction']))<1e-7
            assert np.allclose(pred(a),pred(a,'fraction')*pred(a,'individual'),rtol=1e-11)
            if a not in ('W','start','R0','J0'):
                assert abs(float(geom[a]['norm_ratio'])-1)<1e-5
        for a in bd:
            assert float(bd[a]['upper'])>=float(bd[a]['lower'])-1e-7
            for col in ('dual','step'):
                weights=[float(dual[a,k][col]) for k in range(10)]
                assert abs(sum(weights)-1)<1e-7 and min(weights)>=0
        rlo,rhi,jlo,jhi=[float(bd[a][k]) for a in ('R','J') for k in ('lower','upper')]
        f=pred('F','fraction').min()
        assert rhi>=f-1e-6 and jhi>=rlo-1e-6
        cert.append(record(F_fraction=f,Rlo=rlo,Rhi=rhi,Jlo=jlo,Jhi=jhi,
                          R_gap=rhi-rlo,J_gap=jhi-jlo,certified_extra=jlo-rhi,
                          possible_extra=jhi-rlo,in_basis=rlo-f,
                          F_op=float(geom['F']['op_ratio']),J_op=float(geom['J']['op_ratio']),
                          R_op=float(geom['R']['op_ratio']),J_angle=float(geom['J']['mean_angle']),
                          J0_norm_ratio=float(geom['J0']['norm_ratio']),R0_norm_ratio=float(geom['R0']['norm_ratio']),
                          J_fraction=pred('J','fraction').min(),R_fraction=pred('R','fraction').min(),
                          min_q=int(pred('F','n').min()),max_q=int(pred('F','n').max()),
                          min_v=int(actual('frozen','F','v_n').min()),max_v=int(actual('frozen','F','v_n').max()),
                          c_min=pred('F','individual').min(),c_max=pred('F','individual').max()))
        m=np.minimum(pred('F','n'),actual('frozen','F','v_n'))
        keep=np.argsort(m,kind='stable')[2:]
        low=int(pred('F','fraction').argmin())
        at_risk=int(actual('frozen','start','v_margin').argmin())
        for h in HEADS:
            for a in ARMS:
                rec=record(head=h,arm=a)
                for g in ('q','v','old','new'):
                    z=g+'_'
                    masses=actual(h,a,z+'n')
                    assert (masses==actual(h,'F',z+'n')).all() and min(masses)>0
                    for field in ('n','hits','within','stolen','cross','kept','start_lost','start_gained','fed_lost','fed_gained'):
                        rec[z+field]=int(actual(h,a,z+field).sum())
                    assert rec[z+'hits']==rec[z+'within']-rec[z+'stolen']==rec[z+'kept']+rec[z+'start_gained']
                    assert rec[z+'hits']-actual(h,'F',z+'hits').sum()==rec[z+'fed_gained']-rec[z+'fed_lost']
                    for key in ('hits','within','stolen','cross'):
                        rec[z+('acc' if key=='hits' else key+'_pct')]=100*rec[z+key]/rec[z+'n']
                    for key in ('loss','margin'):
                        rec[z+key]=np.average(actual(h,a,z+key),weights=masses)
                assert (rec['old_n'],rec['new_n'])==SIZES[t]
                rec['all_acc']=100*(rec['old_hits']+rec['new_hits'])/(rec['old_n']+rec['new_n'])
                rec['old_retention']=100*rec['old_kept']/actual(h,'start','old_hits').sum()
                points.append(rec)
                gains=actual(h,a,'v_margin')-actual(h,'start','v_margin')
                incr=actual(h,a,'v_margin')-actual(h,'F','v_margin')
                weak.append(record(head=h,arm=a,lowest_pred_slot=low,lowest_pred_v_n=int(actual(h,a,'v_n')[low]),
                    lowest_pred_gain=gains[low],lowest_pred_vs_F=incr[low],lowest_actual_slot=int(gains.argmin()),
                    min_gain=min(gains),min_vs_F=min(incr),better_vs_F=int((incr>0).sum()),
                    lowest_start_slot=at_risk,lowest_start_vs_F=incr[at_risk],min_gain_8=min(gains[keep]),
                    mean_gain=gains.mean(),median_gain=np.median(gains)))
            for other in ('R','F','M','S','N','I','L','W'):
                target=pred('J')-pred(other)
                rel=pred('J','fraction')-pred(other,'fraction')
                q=actual(h,'J','q_margin')-actual(h,other,'q_margin')
                v=actual(h,'J','v_margin')-actual(h,other,'v_margin')
                ranking.append(record(head=h,reference=other,rho_q=rho(target,q),rho_v=rho(target,v),
                    rho_v_8=rho(target[keep],v[keep]),sign_q=int((target*q>0).sum()),sign_v=int((target*v>0).sum()),
                    rho_relative=rho(rel,v/pred('F','individual')),avg_pred=target.mean(),
                    avg_q=q.mean(),avg_v=v.mean(),min_v=min(v)))
                for k in range(10):
                    pairs.append(record(head=h,reference=other,slot=k,fit=c[h,'F',k]['fit'],q_n=c[h,'F',k]['q_n'],
                        v_n=c[h,'F',k]['v_n'],kept8=int(k in keep),weakF=int(k==low),pred_margin=target[k],
                        q_margin=q[k],v_margin=v[k],v_net=int(c[h,'J',k]['v_hits'])-int(c[h,other,k]['v_hits'])))
    for tag,data in [('CERTIFICATE',cert),('RANKING',ranking),('POINTS',points),('WEAKEST',weak),('CLIENT_PAIRS',pairs)]:
        write(out/(tag+'.csv'),data)
    by={(r['seed'],r['stage'],r['head'],r['arm']):r for r in points}
    def vector(head,arm,metric):
        return np.array([by[i,t,head,arm][metric] for i,t in keys])
    def contrast(head,a,b,metric):
        return vector(head,a,metric)-vector(head,b,metric)
    comparisons=[]
    for h in HEADS:
        for a,b in ([('J',u) for u in ('F','M','R','S','N','I','L','W')]+
                    [(u,'F') for u in ARMS if u not in ('F','J')]+[('J0','R0')]):
            row=dict(head=h,arm=a,reference=b)
            for x in ('q_acc','v_acc','v_within_pct','v_stolen_pct','v_cross_pct','new_acc',
                      'new_within_pct','new_stolen_pct','old_acc','old_within_pct','old_stolen_pct',
                      'old_retention','all_acc','q_margin','v_margin','new_margin','old_margin'):
                row[x]=contrast(h,a,b,x).mean()
            v=contrast(h,a,b,'v_acc')
            row.update(v_wins=int((v>0).sum()),v_ties=int((v==0).sum()),
                       old_wins=int((contrast(h,a,b,'old_acc')>0).sum()))
            for i in (0,1):
                sel=[s==i for s,t in keys]
                row['seed'+str(i)+'_V']=v[sel].mean() if any(sel) else None
            comparisons.append(row)
    write(out/'CONTRASTS.csv',comparisons)
    if partial:
        return
    fl=[r for r in bundle['flow'] if r['arm']=='F']
    assert [sum(int(r[k]) for r in fl) for k in ('learned','learn_lost','learn_lost_old')]==[188,114,81]
    gate=[]
    def test(claim,metric,value,threshold,strict=False):
        passed=value>threshold if strict else value>=threshold
        gate.append(dict(claim=claim,metric=metric,value=value,rule='>' if strict else '>=',
                         threshold=threshold,passed=int(passed)))
    extra=np.array([r['certified_extra'] for r in cert])
    test('geometry','mean',extra.mean(),.02)
    test('geometry','count_ge_002',int((extra>=.02).sum()),4)
    rr=np.array([r['rho_v'] for r in ranking if r['head']=='frozen' and r['reference']=='R'])
    test('ranking','rho_mean',rr.mean(),.30)
    test('ranking','positive',int((rr>0).sum()),4)
    for r in comparisons:
        if r['arm']!='J' or r['head']!='rebuilt' or r['reference']=='W':
            continue
        if r['reference']=='F':
            for col,goal in [('v_acc',.30),('v_wins',4),('seed0_V',0),('seed1_V',0),
                             ('new_acc',0),('all_acc',0),('old_acc',-.10),('old_within_pct',-.10)]:
                test('performance',col,r[col],goal,col.startswith('seed'))
        else:
            name='attribution_vs_'+r['reference']
            test(name,'v_acc',r['v_acc'],0,True)
            test(name,'v_wins',r['v_wins'],4)
    assert len(gate)==24
    write(out/'GATE.csv',gate)
    print('verified',len(keys),'points',len(bundle['clients']),'client records')
    for item in dict.fromkeys(x['claim'] for x in gate):
        print(item,all(x['passed'] for x in gate if x['claim']==item))


if __name__=='__main__':
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else BASE,
              Path(sys.argv[2]) if len(sys.argv)>2 else BASE,'--partial' in sys.argv[3:])
