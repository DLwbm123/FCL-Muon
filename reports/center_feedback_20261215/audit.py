"""Supplementary checks on held-out transfer. They do not control any gate."""
from itertools import combinations
from statistics import mean
from summarize import BASE, read, write

PROBES=('H','Z','L','S','W','R')


def sign(x):
    return int(x>0)-int(x<0)


def audit(src=BASE,out=BASE):
    def key(r):
        return int(r['seed']),int(r['stage']),r['arm']
    inputs={key(r):r for r in read(src/'ESTIMATE.csv')}
    points={key(r):r for r in read(src/'POINTS.csv') if r['head']=='rebuilt'}
    bounds={key(r):r for r in read(src/'BOUNDS.csv')}
    clients={(key(r),int(r['slot'])):r for r in read(src/'CLIENTS.csv') if r['head']=='rebuilt'}
    pairs=[]
    detail=[]
    conversion=[]
    for i,t in sorted({k[:2] for k in inputs}):
        def value(a,col):
            return float(inputs[i,t,a][col])
        def diff(a,b,col):
            return value(a,col)-value(b,col)
        def total(a,col):
            return sum(int(clients[(i,t,a),k][col]) for k in range(10))
        def rates(a):
            r=points[i,t,a]
            within,lost,n=[int(r[k]) for k in ('v_within','v_stolen','v_n')]
            assert n>=within>0 and within-lost==int(r['v_hits'])
            return within/n,lost/within
        x,beta=rates('H')
        for ctrl in ('F','D','Z','L','S','W','R'):
            u,gamma=rates(ctrl)
            # The loss-rate term and the within-only term use symmetric averages.
            opportunity=100.*(x-u)*.5*(beta+gamma)
            conditional=100.*(beta-gamma)*.5*(x+u)
            inside=100.*(x-u)
            effect=float(points[i,t,'H']['v_acc'])-float(points[i,t,ctrl]['v_acc'])
            assert abs(inside-opportunity-conditional-effect)<1.e-9
            conversion.append(dict(seed=i,stage=t,reference=ctrl,inside_pp=inside,
                rate_H_pct=100.*beta,rate_reference_pct=100.*gamma,
                lost_opportunity_pp=opportunity,lost_conditional_pp=conditional,
                net_pp=effect))
        # R is evaluated with the very same stacked gradient and denominator as H.
        lo=float(bounds[i,t,'H']['lower'])
        hi=float(bounds[i,t,'R']['upper'])
        detail.append(dict(seed=i,stage=t,H_lower=lo,R_upper=hi,extra_lower=lo-hi,
                           H_F_pred=diff('H','F','predicted'),H_F_q=diff('H','F','q_gain'),
                           H_F_v=diff('H','F','v_gain'),H_L_pred=diff('H','L','predicted'),
                           H_L_q=diff('H','L','q_gain'),H_L_v=diff('H','L','v_gain'),
                           H_F_q_hits=int(diff('H','F','q_hits')),H_F_v_hits=int(diff('H','F','v_hits')),
                           H_F_v_gain=total('H','v_fed_gained'),H_F_v_loss=total('H','v_fed_lost'),
                           q_n=total('H','q_n'),v_n=total('H','v_n'),
                           q_F_nearest_old=total('F','q_nearest_old'),q_H_nearest_old=total('H','q_nearest_old'),
                           v_F_nearest_old=total('F','v_nearest_old'),v_H_nearest_old=total('H','v_nearest_old')))
        for a,b in combinations(PROBES,2):
            change={k:diff(a,b,k) for k in ('predicted','q_gain','v_gain','q_hits','v_hits','v_internal','v_competition')}
            assert change['v_hits']==change['v_internal']+change['v_competition']
            pairs.append(dict(seed=i,stage=t,a=a,b=b,**change))
    write(out/'TRANSFER.csv',detail)
    write(out/'CONVERSION.csv',conversion)
    write(out/'ORDER_PAIRS.csv',pairs)
    results=[]
    for target in ('q_gain','v_gain','v_hits','v_internal','v_competition'):
        for signal in ('predicted','q_gain','q_hits'):
            if target==signal:
                continue
            subset=[p for p in pairs if p[target]!=0]
            def match(p):
                return sign(p[signal])*sign(p[target])
            grouped=[]
            for s in detail:
                obs=[match(p) for p in subset if (p['seed'],p['stage'])==(s['seed'],s['stage'])]
                if obs:
                    grouped.append((mean(obs)+1)/2)
            results.append(dict(target=target,signal=signal,total=len(pairs),outcome_ties=len(pairs)-len(subset),
                                correct=sum(match(p)>0 for p in subset),forecast_ties=sum(match(p)==0 for p in subset),
                                wrong=sum(match(p)<0 for p in subset),starts=len(grouped),
                                average=mean(grouped) if grouped else None))
    write(out/'ORDERING.csv',results)


if __name__=='__main__':
    audit()
