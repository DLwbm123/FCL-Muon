"""Scalar-only analysis. No training or prediction files are required."""
import sys
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'bounded_update_20261215'))
from tables import NAMES,HEADS,read,write,rho,load,SIZES
sys.path.pop(0)

ARMS=('start','F','D','C','P','T','R','M','S','N','I','L','Fs','Ds','Dh')
SHAPE=('C','P','T','R','M','S','N','I','L')


def consider(previous):
    rows=read(previous/'CERTIFICATE.csv')
    assert len(rows)==6 and len(read(previous/'END.csv'))==2
    elevated=sum(float(r['D_hist_fro'])>1.05 for r in rows)
    margin=sum(int(r['better'])>=7 for r in rows)
    return elevated,margin,elevated>=4 and margin>=4


def summarize(src=BASE,out=BASE,partial=False):
    out.mkdir(exist_ok=True,parents=True)
    table,keys=load(src,out,partial)
    points,cert,paired,weak,rescue=[],[],[],[],[]
    for i,t in keys:
        def rows(name):
            return [r for r in table[name] if (int(r['seed']),int(r['stage']))==(i,t)]
        def rec(**kw):
            return dict(seed=i,stage=t,**kw)
        geo={r['arm']:r for r in rows('geometry')}
        b={r['arm']:r for r in rows('bounds')}
        w={(r['arm'],int(r['slot'])):r for r in rows('dual')}
        p={(r['arm'],int(r['slot'])):r for r in rows('pred')}
        c={(r['arm'],r['head'],int(r['slot'])):r for r in rows('clients')}
        assert len(geo)==15 and len(b)==9 and len(w)==90 and len(p)==150
        assert len(c)==len(rows('clients'))==300 and len(rows('flow'))==150
        assert len(rows('check'))==15 and len(rows('lock'))==30 and len(rows('layers'))==180
        assert all(float(r['ref_loss_max_abs'])<=1.e-7 and int(r['train_steps'])==0 for r in rows('check'))
        def value(a,h,x):
            return np.array([float(c[a,h,k][x]) for k in range(10)])
        def pred(a,x='fraction'):
            return np.array([float(p[a,k][x]) for k in range(10)])
        for r in rows('lock'):
            assert int(r['read_test'])==0 and int(r['q_hits'])==sum(value(r['arm'],r['head'],'q_hits'))
        for a in SHAPE:
            assert float(geo[a]['physical_excess'])<=1.e-5
            if a not in ('T','P'):
                assert float(geo[a]['history_excess'])<=1.e-5
            if a!='P':
                assert float(geo[a]['hist_fro_ratio'])<=1.e-5+1
            assert float(b[a]['deployed_lower'])<=float(b[a]['upper'])+1.e-5
            assert float(b[a]['projected_error'])<1.e-7
            for col in ('dual','step'):
                u=[float(w[a,k][col]) for k in range(10)]
                assert abs(sum(u)-1)<1.e-7 and min(u)>=0
            if a in ('C','P','T','R'):
                d=pred(a)-pred('F')
                assert abs(float(b[a]['deployed_lower'])-min(d))<1.e-6 and min(d)>=-1.01e-6
        for a in ('Fs','Ds','Dh'):
            col='hist_fro_ratio' if a=='Dh' else 'norm_ratio'
            assert abs(float(geo[a][col])/float(geo['C'][col])-1)<1.e-5
        for a in ARMS:
            assert np.allclose(pred(a)*pred(a,'individual'),pred(a,'pred_margin'))
            assert abs(float(geo[a]['worst_fraction'])-min(pred(a)))<1.e-7
            lay=[r for r in rows('layers') if r['arm']==a]
            assert min(float(r['factor_rank_ratio']) for r in lay)>1.e-7 and len(lay)==12
            assert abs(np.sqrt(sum(float(r['physical_energy']) for r in lay))-float(geo[a]['norm']))<1.e-5
            flow=[r for r in rows('flow') if r['arm']==a]
            assert len(flow)==10
            counts={x:sum(int(r[x]) for r in flow) for x in ('learned','learn_lost','learn_lost_old',
                'learn_kept','learn_extra_lost','learn_rescued','learn_rescued_old','fed_rescued','fed_new_loss')}
            assert counts['learned']==counts['learn_kept']+counts['learn_lost']
            rescue.append(rec(arm=a,**counts,net_learned=counts['learn_rescued']-counts['learn_extra_lost'],
                             net_all=counts['fed_rescued']-counts['fed_new_loss']))
        q=value('F','frozen','q_n')
        v=value('F','frozen','v_n')
        keep=np.argsort(np.minimum(q,v),kind='stable')[2:]
        low=pred('F').argmin()
        for h in HEADS:
            for a in ARMS:
                row=rec(head=h,arm=a)
                for z in ('q_','v_','old_','new_'):
                    n=value(a,h,z+'n')
                    assert np.all(n==value('F',h,z+'n')) and min(n)>0
                    for x in ('n','hits','within','stolen','cross','kept','start_lost','start_gained','fed_lost','fed_gained'):
                        row[z+x]=int(value(a,h,z+x).sum())
                    assert row[z+'hits']==row[z+'within']-row[z+'stolen']==row[z+'kept']+row[z+'start_gained']
                    assert row[z+'hits']-sum(value('F',h,z+'hits'))==row[z+'fed_gained']-row[z+'fed_lost']
                    for x in ('hits','within','stolen','cross'):
                        row[z+('acc' if x=='hits' else x+'_pct')]=100*row[z+x]/row[z+'n']
                    for x in ('margin','loss'):
                        row[z+x]=np.average(value(a,h,z+x),weights=n)
                assert (row['old_n'],row['new_n'])==SIZES[t]
                row['all_acc']=100*(row['old_hits']+row['new_hits'])/sum(SIZES[t])
                row['old_retention']=100*row['old_kept']/sum(value('start',h,'old_hits'))
                points.append(row)
                dv=value(a,h,'v_margin')-value('F',h,'v_margin')
                dq=value(a,h,'q_margin')-value('F',h,'q_margin')
                pre=pred(a,'pred_margin')-pred('F','pred_margin')
                weak.append(rec(head=h,arm=a,min_v=min(dv),mean_v=dv.mean(),better=int((dv>0).sum()),
                     min_v_8=min(dv[keep]),better_8=int((dv[keep]>0).sum()),low_slot=low,low_vs_F=dv[low],
                     rho_v=rho(pre,dv) if a!='F' else None,rho_q=rho(pre,dq) if a!='F' else None))
                if a=='C':
                    for k in range(10):
                        paired.append(rec(head=h,slot=k,q_n=int(q[k]),v_n=int(v[k]),
                            weak=int(k==low),kept_8=int(k in keep),delta_frac=pred(a)[k]-pred('F')[k],
                            pred_margin=pre[k],q_margin=dq[k],v_margin=dv[k],
                            v_net=int(value(a,h,'v_hits')[k]-value('F',h,'v_hits')[k])))
        dv=value('C','frozen','v_margin')-value('F','frozen','v_margin')
        cert.append(rec(C_lower=float(b['C']['deployed_lower']),R_upper=float(b['R']['upper']),
            certified_extra=float(b['C']['deployed_lower'])-float(b['R']['upper']),
            C_gap=float(b['C']['deploy_gap']),C_fallback=int(b['C']['fallback']),
            C_norm=float(geo['C']['norm_ratio']),C_hist=float(geo['C']['hist_fro_ratio']),
            C_angle=float(geo['C']['mean_angle']),C_old_excess=float(geo['C']['history_excess']),
            D_old_excess=float(geo['D']['history_excess']),P_old_excess=float(geo['P']['history_excess']),
            T_old_excess=float(geo['T']['history_excess']),actual_min=min(dv),actual_min8=min(dv[keep]),
            better=int((dv>0).sum()),better8=int((dv[keep]>0).sum())))
    for n,data in [('POINTS',points),('CERTIFICATE',cert),('CLIENT_PAIRS',paired),('WEAKEST',weak),('RESCUE',rescue)]:
        write(out/(n+'.csv'),data)
    lookup={(r['seed'],r['stage'],r['head'],r['arm']):r for r in points}
    contrasts=[]
    for h in HEADS:
        for a,z in [('C',z) for z in ARMS if z!='C']+[(z,'F') for z in ARMS if z not in ('F','C')]:
            r=dict(head=h,arm=a,reference=z)
            for metric in ('q_acc','v_acc','v_within_pct','v_stolen_pct','v_margin','old_acc','old_within_pct',
                           'old_stolen_pct','old_retention','new_acc','new_within_pct','new_stolen_pct','all_acc'):
                x=np.array([lookup[i,t,h,a][metric]-lookup[i,t,h,z][metric] for i,t in keys])
                r[metric]=x.mean()
                if metric in ('v_acc','old_acc'):
                    prefix=metric.split('_')[0]
                    r[prefix+'_wins']=int((x>0).sum())
                    r[prefix+'_ties']=int((x==0).sum())
                if metric=='v_acc':
                    for i in (0,1):
                        mask=[s==i for s,_ in keys]
                        r['seed'+str(i)+'_V']=x[mask].mean() if any(mask) else None
            contrasts.append(r)
    write(out/'CONTRASTS.csv',contrasts)
    if partial:
        return
    assert [sum(r[k] for r in rescue if r['arm']=='F') for k in ('learned','learn_lost','learn_lost_old')]==[188,114,81]
    gate=[]
    def test(claim,metric,value,threshold,strict=False):
        passed=value>threshold if strict else value>=threshold
        gate.append(dict(claim=claim,metric=metric,value=value,rule='>' if strict else '>=',
                         threshold=threshold,passed=int(passed)))
    d=np.array([r['certified_extra'] for r in cert])
    test('basis','mean',d.mean(),.005)
    test('basis','count_ge_0005',int((d>=.005).sum()),4)
    test('feasible','positive',sum(int(r['C_lower']>0 and not r['C_fallback']) for r in cert),4)
    test('transfer','at_least_seven',sum(int(r['better']>=7) for r in cert),4)
    for r in contrasts:
        if r['head']!='rebuilt' or r['arm']!='C':
            continue
        z=r['reference']
        if z=='start':
            continue
        if z=='F':
            for col,goal in [('v_acc',.30),('v_wins',4),('seed0_V',0),('seed1_V',0),
                             ('new_acc',0),('all_acc',0),('old_acc',-.10),('old_within_pct',-.10)]:
                test('performance',col,r[col],goal,col.startswith('seed'))
        elif z in ('D','Ds','Dh','P','T'):
            for col,goal in [('old_acc',.1),('v_acc',-.15),('new_acc',-.20),('old_wins',4)]:
                test('protection_vs_'+z,col,r[col],goal)
        else:
            label='performance' if z=='Fs' else 'attribution_vs_'+z
            test(label,'v_vs_'+z,r['v_acc'],0,True)
            test(label,'wins_vs_'+z,r['v_wins'],4)
    assert len(gate)==46
    write(out/'GATE.csv',gate)
    print('verified',len(keys),'points',len(table['clients']),'client records')
    for category in dict.fromkeys(x['claim'] for x in gate):
        print(category,all(x['passed'] for x in gate if x['claim']==category))


if __name__=='__main__':
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else BASE,
              Path(sys.argv[2]) if len(sys.argv)>2 else BASE,'--partial' in sys.argv[3:])
