"""Paired ordering and sign summaries. The unit for averages is the start."""
from itertools import combinations
from statistics import fmean
import math

from criteria import FIXED, PROBES, EPS, TOL, direction


def avg(xs):
    x=[a for a in xs if a is not None]
    return fmean(x) if x else None


def ranks(xs,eps):
    return [1+sum(y<x-eps for y in xs)+.5*(sum(abs(y-x)<=eps for y in xs)-1) for x in xs]


def spearman(x,y,eps_y=EPS):
    a,b=ranks(x,TOL),ranks(y,eps_y)
    u,v=fmean(a),fmean(b)
    d=math.sqrt(sum((i-u)**2 for i in a)*sum((i-v)**2 for i in b))
    return sum((i-u)*(j-v) for i,j in zip(a,b,strict=True))/d if d else None


def concord(x,y,eps_y=EPS):
    assert len(x)==len(y)>=2
    delta=[(x[i]-x[j],y[i]-y[j]) for i,j in combinations(range(len(x)),2)]
    def measure(pairs):
        pairs=list(pairs)
        same=wrong=tx=ty=both=0
        for a,b in pairs:
            sa,sb=direction(a,TOL),direction(b,eps_y)
            if not sa and not sb:
                both+=1
            elif not sa:
                tx+=1
            elif not sb:
                ty+=1
            elif sa==sb:
                same+=1
            else:
                wrong+=1
        n=same+wrong
        assert n+tx+ty+both==len(pairs)
        return dict(agree=same,disagree=wrong,tie_pred=tx,tie_real=ty,tie_both=both,
                    rate=same/n if n else None)
    pairs=measure(delta)
    signs={'sign_'+k:v for k,v in measure(zip(x,y,strict=True)).items()}
    return dict(**pairs,rho=spearman(x,y,eps_y),**signs)


TARGETS={
    'dual':('v_stolen_reduction','v_acc_gain','v_target_net','temp_stolen_reduction',
            'temp_acc_gain','new_stolen_reduction','new_acc_gain'),
    'single':('v_stolen_reduction','v_acc_gain','v_target_net','temp_stolen_reduction',
              'temp_acc_gain','new_stolen_reduction','new_acc_gain'),
    'risk':('old_stolen_reduction','old_acc_gain','old_cross_reduction'),
}


def evaluate(points,clients):
    """Clients are local disjoint slots for each start. No pooling inside the solve."""
    out,details,local=[],[],[]
    for (s,t),arms in points.items():
        f=arms['F']
        row={}
        for a in FIXED:
            now=arms[a]
            delta=lambda field:now[field]-f[field]
            row[a]=dict(seed=s,stage=t,arm=a,dual=now['dual_gain'],single=now['single_gain'],
                         risk=now['risk_gain'],v_stolen_reduction=-delta('v_stolen_pct'),
                         v_acc_gain=delta('v_acc'),v_target_net=100*(now['v_saved']-now['v_lost'])/now['v_n'],
                         temp_stolen_reduction=-delta('temp_stolen_pct'),temp_acc_gain=delta('temp_acc'),
                         new_stolen_reduction=-delta('new_stolen_pct'),new_acc_gain=delta('new_acc'),
                         old_stolen_reduction=-delta('old_stolen_pct'),old_acc_gain=delta('old_acc'),
                         old_cross_reduction=-delta('old_cross_pct'))
            out.append(row[a])
        for group,arms0 in [('fixed',FIXED),('rotation',PROBES)]:
            for name,tests in TARGETS.items():
                for metric in tests:
                    x,y=([row[a][k] for a in arms0] for k in (name,metric))
                    details.append(dict(seed=s,stage=t,scope=group,signal=name,outcome=metric,**concord(x,y)))
        for k in range(10):
            ranks_client={r['arm']:r for r in clients if (r['seed'],r['stage'],r['slot'])==(s,t,k)
                          and r['head']=='rebuilt' and r['arm'] in FIXED}
            assert len(ranks_client)==4
            for name in ('dual','single'):
                for metric in ('v_stolen_pct','v_acc'):
                    x=[ranks_client[a]['q_'+name+'_gain'] for a in FIXED]
                    y=[ranks_client[a][metric+'_pp']*(-1 if 'stolen' in metric else 1) for a in FIXED]
                    local.append(dict(seed=s,stage=t,slot=k,signal=name,outcome=metric,
                                      v_n=ranks_client['W']['v_n'],**concord(x,y)))
    summaries=[]
    keys=sorted(set((r['scope'],r['signal'],r['outcome']) for r in details))
    for key in keys:
        cases=[r for r in details if (r['scope'],r['signal'],r['outcome'])==key]
        assert len(cases)==len(points)
        counts={k:sum(r[k] for r in cases) for k in cases[0]
                if k.removeprefix('sign_') in ('agree','disagree','tie_pred','tie_real','tie_both')}
        summaries.append(dict(scope=key[0],signal=key[1],outcome=key[2],
                    informative=sum(r['rate'] is not None for r in cases),
                    concordance=avg(r['rate'] for r in cases),spearman=avg(r['rho'] for r in cases),
                    sign_concordance=avg(r['sign_rate'] for r in cases),**counts))
    return out,details,summaries,local
