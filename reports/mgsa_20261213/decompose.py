"""Descriptive decompositions from existing counts only. Cannot change any gate."""
import numpy as np
from criteria import HEADS, ARMS, GROUPS, TOL, SOURCES, direction
from validation import by_arm,read_terms


def boundary(groups):
    """Explain saturation without changing u or running a new candidate."""
    out=[]
    for (s,t),table in groups.items():
        lock=by_arm(table['lock'])
        for sys in table['system']:
            side=sys['side']
            G,q=read_terms(sys)
            ell=np.array([float(sys['ell0']),float(sys['ell1'])])
            m=q-G@np.ones(2)
            unconstrained=q.sum()/G.sum() if G.sum()>1e-18 else None
            actual=lock['raw' if side=='dual' else 'one_raw']
            full=int(float(actual['alpha'])==float(actual['beta'])==1.)
            # If both marginal gains are positive at the corner and it
            # is feasible, strict optimality there follows by concavity.
            cert=int(min(m)>1e-12 and ell.sum()<=0.)
            if cert:
                assert full
            pred=float(lock['arc'][side+'_pred'])
            real=float(lock['arc'][side+'_gain'])
            out.append(dict(seed=s,stage=t,side=side,q_targets=int(sys['target']),
                half_grad_alpha=m[0],half_grad_beta=m[1],old_slope_sum=ell.sum(),
                risk_all_feasible=int(max(ell)<=0),unconstrained_uniform=unconstrained,
                corner_cert=cert,suggested_full=full,decision=actual['decision'],
                arc_pred=pred,arc_actual=real,arc_error=pred-real,
                realized_share=real/pred if abs(pred)>TOL else None))
    return out


def transition(data,base,g):
    """H is a hit, J a stolen hit, I a within-group error. Rows are FedAvg."""
    x=lambda k:data[g+'_'+k]
    f=lambda k:base[g+'_'+k]
    before=[f('hits'),f('stolen'),f('n')-f('within')]
    after=[x('hits'),x('stolen'),x('n')-x('within')]
    hh,hj=f('hits')-x('lost'),x('sacrificed')
    jh,jj=x('saved'),x('stayed_stolen')
    ih,ij=x('gained')-jh,x('stolen')-hj-jj
    mat=np.array([[hh,hj,before[0]-hh-hj],[jh,jj,before[1]-jh-jj],[ih,ij,before[2]-ih-ij]])
    assert mat.min()>=0 and np.array_equal(mat.sum(0),after) and np.array_equal(mat.sum(1),before)
    direct=jh-hj
    other=ih-mat[0,2]
    indirect=mat[1,2]-ij
    assert direct+other==x('hits')-f('hits')
    assert direct+indirect==f('stolen')-x('stolen')
    counts={i+'_to_'+j:int(mat[u,v]) for u,i in enumerate('HJI') for v,j in enumerate('HJI')}
    return dict(n=x('n'),before_stolen=before[1],after_stolen=after[1],**counts,
                net_hits=direct+other,net_saved=direct,net_other_hits=int(other),
                stolen_reduction=direct+indirect,stolen_to_error_net=int(indirect))


def flows(results):
    reference={(r['seed'],r['stage'],r['head']):r for r in results if r['arm']=='F'}
    rows=[]
    for r in results:
        s,t,h=r['seed'],r['stage'],r['head']
        for g in GROUPS:
            counts=transition(r,reference[s,t,h],g)
            rows.append(dict(seed=s,stage=t,head=h,arm=r['arm'],group=g,**counts))
    pooled=[]
    for h in HEADS:
        for a in ARMS:
            for g in GROUPS:
                sub=[r for r in rows if (r['head'],r['arm'],r['group'])==(h,a,g)]
                pooled.append(dict(head=h,arm=a,group=g,
                                   **{key:sum(r[key] for r in sub) for key in counts}))
    return rows,pooled


def choices(groups,results):
    by_pt={(r['seed'],r['stage'],r['arm']):r for r in results if r['head']=='rebuilt'}
    rows=[]
    for (s,t),table in groups.items():
        lock=by_arm(table['lock'])
        f=by_pt[s,t,'F']
        for a in ('raw','common_raw','one_raw','arc'):
            deployed={v:k for k,v in SOURCES.items()}.get(a,a)
            side='single' if a=='one_raw' else 'dual'
            r=lock[a]
            x=by_pt[s,t,a]
            qp,qa,rp,ra=map(float,(r[side+'_pred'],r[side+'_gain'],r['risk_pred'],r['risk_gain']))
            same=all(r[k]==lock['common_raw'][k] for k in ['alpha','beta'])
            secant=direction(qp,TOL)*direction(qa,TOL)
            rows.append(dict(seed=s,stage=t,arm=a,side=side,source_for=deployed,
                       alpha=r['alpha'],beta=r['beta'],decision=r['decision'],
                       same_as_uniform=int(same),q_pred=qp,q_actual=qa,q_prediction_error=qp-qa,
                       q_sign_agrees=int(secant>0) if secant else None,risk_pred=rp,risk_actual=ra,
                       q_loss_check=int(qa>TOL),old_risk_check=int(ra>=-TOL),
                       temp_v_score_gain=x['v_'+side],temp_v_net=x['temp_hits']-f['temp_hits'],
                       temp_v_stolen_reduction=f['temp_stolen']-x['temp_stolen'],
                       v_net=x['v_hits']-f['v_hits'],v_stolen_reduction=f['v_stolen']-x['v_stolen'],
                       old_net=x['old_hits']-f['old_hits'],old_stolen_reduction=f['old_stolen']-x['old_stolen'],
                       new_net=x['new_hits']-f['new_hits'],new_stolen_reduction=f['new_stolen']-x['new_stolen'],
                       all_seen_delta_pp=x['all_seen']-f['all_seen']))
    return rows
