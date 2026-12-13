"""Frozen comparisons and decisions, shared by the evaluator and public audit."""
POINTS = tuple((s,t) for s in (0,1) for t in (2,5,10))
HEADS = ('rebuilt','frozen')
GROUPS = ('q','v','old','new')
PRIMARY = ('F','W','common','mgsa','shuffle')
PROBES = ('current','history','arc')
FIXED = ('W',*PROBES)
ARMS = (*PRIMARY,'proj',*PROBES,'common_raw','raw','one_raw','one_side',
        'shuffle_raw','flip','shuffle_arc','reverse_arc')
ANGLES = dict(F=(0.,0.), current=(1.,0.), history=(0.,1.), arc=(1.,1.))
CONTROLS = dict(shuffle='mgsa', shuffle_raw='raw', flip='mgsa',
                shuffle_arc='arc',reverse_arc='arc')
SOURCES = dict(common='common_raw',mgsa='raw',one_side='one_raw')
EPS = 1e-9
TOL = 1e-12


def direction(x, tol=EPS):
    return int(x>tol)-int(x < -tol)


def evidence(s):
    return s['informative']>=4 and s['concordance']>.5


def gates(x, y, z):
    """x contains MGSA minus F, except differences vs the two named controls.
    y and z are the two Q predictors and old-risk ordering results, respectively.
    """
    primary = dict(seed0=x['seed0']>EPS, seed1=x['seed1']>EPS,
                   old=x['old']>=-EPS, new=x['new']>EPS, v_wins=x['v_wins']>=4,
                   old_stolen=x['old_stolen'] < -EPS, new_stolen=x['new_stolen'] < -EPS,
                   vs_common=x['vs_common']>EPS,vs_shuffle=x['vs_shuffle']>EPS)
    both,one = y
    proxy = dict(dual=evidence(both),old_proxy=evidence(z),
                 beats_one=(one['informative']>=4 and both['informative']>=4
                            and both['concordance']>one['concordance']+TOL))
    return dict(**primary, **proxy, effect=all(primary.values()), prediction=all(proxy.values()),
                advance=all(primary.values()) and all(proxy.values()))
