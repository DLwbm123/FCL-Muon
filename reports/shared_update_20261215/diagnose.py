"""Exploratory scale and hit diagnostics added after inspecting the first endpoint."""
from pathlib import Path

import numpy as np
from report import read,write,rho,BASE,ARMS,HEADS


def diagnose(src=BASE):
    clients,pts,pr,du,flow=[read(src/(n+'.csv')) for n in ('CLIENTS','POINTS','PRED','DUAL','FLOW')]
    keys=sorted({(int(r['seed']),int(r['stage'])) for r in pts})
    output,delta,net=[],[],[]
    for i,t in keys:
        def keep(rows):
            return [r for r in rows if int(r['seed'])==i and int(r['stage'])==t]
        def row(**kw):
            return dict(seed=i,stage=t,**kw)
        p={(r['arm'],int(r['slot'])):r for r in keep(pr)}
        d={(r['arm'],int(r['slot'])):r for r in keep(du)}
        c={(r['head'],r['arm'],int(r['slot'])):r for r in keep(clients)}
        def pred(u,x):
            return np.array([float(p[u,k][x]) for k in range(10)])
        solo=pred('F','individual')
        a=pred('J','pred_margin')-pred('R','pred_margin')
        pct=a/solo
        scalar=np.dot(solo,a)/np.dot(solo,solo)
        residual=np.linalg.norm(a-scalar*solo)/np.linalg.norm(a)
        y=pred('J0','pred_margin')-pred('R0','pred_margin')
        for h in HEADS:
            def obs(u,x):
                return np.array([float(c[h,u,k][x]) for k in range(10)])
            actual=obs('J','v_margin')-obs('R','v_margin')
            q=obs('J','q_margin')-obs('R','q_margin')
            norm=lambda x:float(np.linalg.norm(x))
            output.append(row(head=h,rho_pred=rho(a,actual),rho_personal=rho(solo,actual),
                              rho_input=rho(a,solo),relative_residual=residual,slope=scalar,
                              relative_range=np.ptp(pct),relative_mean=np.mean(pct),
                              all_lambdas_min=min(float(d[u,k]['dual']) for u in ('R','J') for k in range(10)),
                              raw_delta=np.mean(y),matched_delta=np.mean(a),observed_Q=q.mean(),
                              observed_V=actual.mean(),pos_V=int((actual>0).sum()),
                              Q_to_V_pred_error=norm(actual-a)/norm(a)))
            for arm in ARMS:
                for ref in ('F','R'):
                    r=row(head=h,arm=arm,reference=ref)
                    for g in ('v','old','new'):
                        for name in ('hits','within','cross','stolen'):
                            col=g+'_'+name
                            r[col]=int((obs(arm,col)-obs(ref,col)).sum())
                        assert r[g+'_hits']==r[g+'_within']-r[g+'_stolen']
                    delta.append(r)
        for u in ARMS:
            r=[f for f in keep(flow) if f['arm']==u]
            assert len(r)==10
            obs={k:sum(int(v[k]) for v in r) for k in ('learned','learn_lost','learn_lost_old',
                'learn_kept','learn_extra_lost','learn_rescued','learn_rescued_old','fed_rescued','fed_new_loss')}
            assert obs['learned']==obs['learn_kept']+obs['learn_lost']
            net.append(row(arm=u,**obs,net_learned=obs['learn_rescued']-obs['learn_extra_lost'],
                           net_all=obs['fed_rescued']-obs['fed_new_loss']))
    write(src/'SCALE.csv',output)
    write(src/'HIT_CHANGES.csv',delta)
    write(src/'RESCUE.csv',net)


if __name__=='__main__':
    diagnose()
