"""Second intervention analysis. Reads only exported counts and scalar summaries."""
import sys
from pathlib import Path

import numpy as np

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'shared_update_20261215'))
from report import rho,read,write,SIZES,HEADS
sys.path.pop(0)

NAMES=('bounds','geometry','pred','dual','lock','clients','flow','check','layers','end')
ARMS=('start','F','J','D','B','R','U','M','S','N','I','L')


def load(src,out,partial):
    data={}
    for name in NAMES:
        path=src/(name.upper()+'.csv')
        if path.exists():
            rows=read(path)
        else:
            rows=[r for file in sorted(src.glob(name+'_*.csv')) for r in read(file)]
            if rows:
                write(out/path.name,rows)
        data[name]=rows
    keys=sorted(set((int(r['seed']),int(r['stage'])) for r in data['clients']))
    assert keys
    if not partial:
        assert keys==[(i,t) for i in range(2) for t in SIZES]
        assert sorted(int(r['seed']) for r in data['end'])==[0,1]
    for r in data['end']:
        assert int(r['train_steps'])==0
        assert max(float(r[k]) for k in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'))<1.e-5
    return data,keys


def consider(previous):
    rows=read(previous/'CERTIFICATE.csv')
    summary=read(previous/'CONTRASTS.csv')
    row,=[r for r in summary if (r['head'],r['arm'],r['reference'])==('rebuilt','J','F')]
    count=sum(float(r['J0_norm_ratio'])>=2 for r in rows)
    v_reached=(float(row['v_acc'])>=.30 and int(row['v_wins'])>=4 and
               min(float(row['seed0_V']),float(row['seed1_V']))>0.)
    assert len(rows)==6 and len(read(previous/'END.csv'))==2
    return count,not v_reached,count>=4 and not v_reached


def summarize(src=BASE,out=BASE,partial=False):
    out.mkdir(parents=True,exist_ok=True)
    data,keys=load(src,out,partial)
    point,bench,change,fragile,share=[],[],[],[],[]
    for i,t in keys:
        def take(tag):
            return [r for r in data[tag] if (int(r['seed']),int(r['stage']))==(i,t)]
        def rec(**fields):
            return dict(seed=i,stage=t,**fields)
        g={r['arm']:r for r in take('geometry')}
        b={r['arm']:r for r in take('bounds')}
        w={(r['arm'],int(r['slot'])):r for r in take('dual')}
        p={(r['arm'],int(r['slot'])):r for r in take('pred')}
        c={(r['head'],r['arm'],int(r['slot'])):r for r in take('clients')}
        assert len(g)==12 and len(b)==9 and len(w)==90 and len(p)==120
        assert len(c)==len(take('clients'))==240 and len(take('flow'))==120
        assert len(take('check'))==12 and len(take('lock'))==24 and len(take('layers'))==144
        assert all(float(r['ref_loss_max_abs'])<=1.e-7 and int(r['train_steps'])==0 for r in take('check'))
        def obs(h,a,col):
            return np.array([float(c[h,a,k][col]) for k in range(10)])
        def pred(a,col='fraction'):
            return np.array([float(p[a,k][col]) for k in range(10)])
        for r in take('lock'):
            assert int(r['read_test'])==0
            assert int(r['q_hits'])==sum(obs(r['head'],r['arm'],'q_hits'))
        q=obs('frozen','F','q_n')
        v=obs('frozen','F','v_n')
        keep=np.argsort(np.minimum(q,v),kind='stable')[2:]
        low=pred('F').argmin()
        for a in ARMS:
            assert np.allclose(pred(a)*pred(a,'individual'),pred(a,'pred_margin'))
            assert abs(float(g[a]['worst_fraction'])-min(pred(a)))<1.e-7
            op=float(g[a]['op_ratio'])
            norm=float(g[a]['norm_ratio'])
            if a!='start':
                assert norm<=1+1.e-5
            if a in ARMS[3:] and a!='U':
                assert op<=1+1.e-5
            lay=[r for r in take('layers') if r['arm']==a]
            assert len(lay)==12 and abs(max(float(r['op_ratio']) for r in lay)-op)<1.e-6
            assert abs(np.sqrt(sum(float(r['physical_energy']) for r in lay))-float(g[a]['norm']))<1.e-6
            if a in b:
                for column in ('dual','step'):
                    u=[float(w[a,k][column]) for k in range(10)]
                    assert min(u)>=0 and abs(sum(u)-1)<1.e-7
                upper=float(b[a]['upper'])
                lower=float(b[a]['deployed_lower'])
                assert lower<=upper+1.e-5
                if a in ('D','R','U'):
                    assert min(pred(a)-pred('F'))>=-1.01e-6
                    assert abs(min(pred(a)-pred('F'))-lower)<1.e-6
                if a=='B':
                    assert abs(min(pred(a))-lower)<1.e-6
            flow=[r for r in take('flow') if r['arm']==a]
            assert len(flow)==10
            counts={x:sum(int(r[x]) for r in flow) for x in ('learned','learn_lost','learn_lost_old',
                'learn_kept','learn_extra_lost','learn_rescued','learn_rescued_old','fed_rescued','fed_new_loss')}
            assert counts['learned']==counts['learn_kept']+counts['learn_lost']
            share.append(rec(arm=a,**counts,net_learned=counts['learn_rescued']-counts['learn_extra_lost'],
                             net_all=counts['fed_rescued']-counts['fed_new_loss']))
        for h in HEADS:
            for a in ARMS:
                row=rec(head=h,arm=a)
                for z in ('q_','v_','old_','new_'):
                    n=obs(h,a,z+'n')
                    assert np.all(n==obs(h,'F',z+'n')) and min(n)>0
                    for metric in ('n','hits','within','stolen','cross','kept','start_lost','start_gained','fed_lost','fed_gained'):
                        row[z+metric]=int(obs(h,a,z+metric).sum())
                    assert row[z+'hits']==row[z+'within']-row[z+'stolen']==row[z+'kept']+row[z+'start_gained']
                    assert row[z+'hits']-sum(obs(h,'F',z+'hits'))==row[z+'fed_gained']-row[z+'fed_lost']
                    for metric in ('hits','within','stolen','cross'):
                        row[z+('acc' if metric=='hits' else metric+'_pct')]=100*row[z+metric]/row[z+'n']
                    for metric in ('margin','loss'):
                        row[z+metric]=np.average(obs(h,a,z+metric),weights=n)
                assert (row['old_n'],row['new_n'])==SIZES[t]
                row['all_acc']=100*(row['old_hits']+row['new_hits'])/sum(SIZES[t])
                row['old_retention']=100*row['old_kept']/sum(obs(h,'start','old_hits'))
                point.append(row)
                df=obs(h,a,'v_margin')-obs(h,'F','v_margin')
                dq=obs(h,a,'q_margin')-obs(h,'F','q_margin')
                pre=pred(a,'pred_margin')-pred('F','pred_margin')
                fragile.append(rec(head=h,arm=a,min_v=min(df),mean_v=df.mean(),better=int((df>0).sum()),
                     min_v_8=min(df[keep]),better_8=int((df[keep]>0).sum()),low_slot=low,low_vs_F=df[low],
                     rho_v=rho(pre,df) if a!='F' else None,rho_q=rho(pre,dq) if a!='F' else None))
                if a=='D':
                    for k in range(10):
                        change.append(rec(head=h,slot=k,q_n=int(q[k]),v_n=int(v[k]),
                              weak=int(low==k),kept_8=int(k in keep),delta_frac=pred(a)[k]-pred('F')[k],
                              pred_margin=pre[k],q_margin=dq[k],v_margin=df[k],
                              v_net=int(obs(h,a,'v_hits')[k]-obs(h,'F','v_hits')[k])))
        delta=obs('frozen','D','v_margin')-obs('frozen','F','v_margin')
        bench.append(rec(F_min=min(pred('F')),J_min=min(pred('J')),B_min=min(pred('B')),
                         B_minus_J=min(pred('B'))-min(pred('J')),D_min=min(pred('D')),
                         min_surplus=min(pred('D')-pred('F')),D_fallback=int(b['D']['fallback']),
                         D_norm=float(g['D']['norm_ratio']),D_op=float(g['D']['op_ratio']),
                         D_hist_fro=float(g['D']['hist_fro_ratio']),U_op=float(g['U']['op_ratio']),
                         D_vs_R_cert=float(b['D']['deployed_lower'])-float(b['R']['upper']),
                         D_gap=float(b['D']['deploy_gap']),D_angle=float(g['D']['mean_angle']),
                         D_active=sum(int(r['near_cap']) for r in take('layers') if r['arm']=='D'),
                         actual_min=min(delta),actual_min8=min(delta[keep]),better=int((delta>0).sum()),
                         better8=int((delta[keep]>0).sum())))
    for n,rows in [('POINTS',point),('CERTIFICATE',bench),('CLIENT_PAIRS',change),('WEAKEST',fragile),('RESCUE',share)]:
        write(out/(n+'.csv'),rows)
    lookup={(r['seed'],r['stage'],r['head'],r['arm']):r for r in point}
    contrasts=[]
    for h in HEADS:
        for a,z in [('D',z) for z in ARMS if z!='D']+[('B','J')]+[(z,'F') for z in ARMS if z not in ('F','D')]:
            r=dict(head=h,arm=a,reference=z)
            for metric in ('q_acc','v_acc','v_within_pct','v_stolen_pct','v_margin','old_acc','old_within_pct',
                           'old_stolen_pct','old_retention','new_acc','new_within_pct','new_stolen_pct','all_acc'):
                v=np.array([lookup[i,t,h,a][metric]-lookup[i,t,h,z][metric] for i,t in keys])
                r[metric]=v.mean()
                if metric=='v_acc':
                    r['v_wins']=int((v>0).sum())
                    r['v_ties']=int((v==0).sum())
                    for i in (0,1):
                        mask=[s==i for s,_ in keys]
                        r['seed'+str(i)+'_V']=v[mask].mean() if any(mask) else None
            contrasts.append(r)
    write(out/'CONTRASTS.csv',contrasts)
    if partial:
        return
    assert [sum(r[k] for r in share if r['arm']=='F') for k in ('learned','learn_lost','learn_lost_old')]==[188,114,81]
    gate=[]
    def test(claim,metric,value,threshold,strict=False):
        passed=value>threshold if strict else value>=threshold
        gate.append(dict(claim=claim,metric=metric,value=value,rule='>' if strict else '>=',
                         threshold=threshold,passed=int(passed)))
    d=np.array([r['B_minus_J'] for r in bench])
    test('physical','mean',d.mean(),.02)
    test('physical','count_ge_002',int((d>=.02).sum()),4)
    test('transfer','positive',sum(int(r['min_surplus']>0 and not r['D_fallback']) for r in bench),4)
    test('transfer','at_least_seven',sum(int(r['better']>=7) for r in bench),4)
    for r in contrasts:
        if r['head']!='rebuilt':
            continue
        a,z=r['arm'],r['reference']
        if (a,z)==('B','J'):
            test('physical_V','v_acc',r['v_acc'],.30)
            test('physical_V','v_wins',r['v_wins'],4)
        if a!='D' or z in ('start','J'):
            continue
        if z=='F':
            for col,goal in [('v_acc',.30),('v_wins',4),('seed0_V',0),('seed1_V',0),
                             ('new_acc',0),('all_acc',0),('old_acc',-.10),('old_within_pct',-.10)]:
                test('performance',col,r[col],goal,col.startswith('seed'))
        elif z=='U':
            test('history','old_acc',r['old_acc'],.1)
            test('history','v_acc',r['v_acc'],-.15)
            test('history','violations',sum(int(u['U_op']>1.00001) for u in bench),4)
        else:
            test('attribution_vs_'+z,'v_acc',r['v_acc'],0,True)
            test('attribution_vs_'+z,'v_wins',r['v_wins'],4)
    assert len(gate)==31
    write(out/'GATE.csv',gate)
    print('verified',len(keys),'points',len(data['clients']),'client records')
    for item in dict.fromkeys(x['claim'] for x in gate):
        print(item,all(x['passed'] for x in gate if x['claim']==item))


if __name__=='__main__':
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else BASE,
              Path(sys.argv[2]) if len(sys.argv)>2 else BASE,'--partial' in sys.argv[3:])
