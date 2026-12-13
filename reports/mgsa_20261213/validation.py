"""Public-table checks. No training, image, model or cluster access."""
import csv
import math
from pathlib import Path
import numpy as np
import geometry
from criteria import ARMS, HEADS, GROUPS, CONTROLS, ANGLES, SOURCES, POINTS, TOL

INPUTS=('clients','check','system','terms','lock','geometry','modes','end')
SIZES={2:(543,716),5:(2498,620),10:(5529,471)}
COUNT=('n','hits','within','cross','stolen','gained','lost','saved','sacrificed','stayed_stolen')


def load(path):
    with open(path, newline='') as f:
        rows=list(csv.DictReader(f))
    assert rows and all(None not in r and None not in r.values() for r in rows), path
    return rows


def save(folder,filename,rows):
    rows=list(rows)
    assert rows,filename
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/filename).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        for row in rows:
            assert row.keys()==rows[0].keys(),(filename,row.keys()^rows[0].keys())
            assert all(math.isfinite(v) for v in row.values() if isinstance(v,(int,float))),row
            out.writerow(row)


def point(r):
    return int(r['seed']),int(r['stage'])


def source(raw,folder,points=POINTS):
    if raw is None:
        return {t:load(folder/(t.upper()+'.csv')) for t in INPUTS}
    tables={}
    for name in INPUTS[:-1]:
        tables[name]=[]
        for s,t in points:
            entries=load(raw/f'{name}_{s}_{t:02d}.csv')
            assert all(point(r)==(s,t) for r in entries)
            tables[name].extend(entries)
    tables['end']=[]
    for seed in (0,1):
        if all((seed,t) in points for t in SIZES) and (raw/f'end_{seed}.csv').exists():
            row,=load(raw/f'end_{seed}.csv')
            assert int(row['seed'])==seed
            tables['end'].append(row)
    return tables


def group_by_point(tables,points=POINTS):
    groups={pt:{} for pt in points}
    for tag,rows in tables.items():
        if tag=='end':
            continue
        assert {point(r) for r in rows}==set(points)
        for pt in points:
            groups[pt][tag]=[r for r in rows if point(r)==pt]
    return groups


def close(a,b,tol=1e-11):
    assert abs(float(a)-float(b))<=tol,(a,b,tol)


def read_terms(row):
    x,y,z,q,w=[float(row[k]) for k in ('g00','g01','g11','q0','q1')]
    return np.array([[x,y],[y,z]]),np.array([q,w])


def by_arm(rows):
    assert len(rows)==len(ARMS)
    d={r['arm']:r for r in rows}
    assert set(d)==set(ARMS)
    return d


def optimum(u,G,q,slope,uniform):
    """Independent supporting-plane test on all vertices of the feasible polygon."""
    a,b=slope
    vertices=[(0.,0.),(1.,1.)]
    if not uniform:
        vertices.extend([(1.,0.),(0.,1.)])
        if b:
            vertices.append((1.,-a/b))
        if a:
            vertices.append((-b/a,1.))
    grad=2*(G@u-q)
    candidates=[v for v in vertices if min(v)>=0 and max(v)<=1 and slope@v<=1e-15]
    assert candidates and min(grad@(v-u) for v in candidates)>=-1e-10


def validate_decisions(table,index):
    locks=by_arm(table['lock'])
    check=by_arm(table['check'])
    systems={r['side']:r for r in table['system']}
    assert len(systems)==len(table['system'])==2 and len(table['terms'])==20
    clients=lambda a:[index['rebuilt',a,k] for k in range(10)]
    weights=np.array([float(r['weight']) for r in clients('F')])
    close(weights.sum(),1)
    for a,r in locks.items():
        assert int(r['test_read_in_trial'])==0
        assert int(r['q_n'])==sum(int(c['q_n']) for c in clients(a))
        assert int(r['q_hits'])==sum(int(c['q_hits']) for c in clients(a))
        close(r['risk_gain'],float(locks['F']['risk'])-float(r['risk']))
        if a in ANGLES:
            assert tuple(map(float,(r['alpha'],r['beta'])))==ANGLES[a]
        if a in CONTROLS:
            other=locks[CONTROLS[a]]
            assert r['source']==CONTROLS[a] and (r['alpha'],r['beta'])==(other['alpha'],other['beta'])
            assert max(float(check[a][k]) for k in ('match_c','match_h'))<=1e-5
    for side in ('dual','single'):
        system=systems[side]
        target=sum(int(r['q_stolen']) for r in clients('F'))
        assert int(system['target'])==target
        source=sorted([r for r in table['terms'] if r['side']==side],key=lambda r:int(r['slot']))
        assert [int(r['slot']) for r in source]==list(range(10))
        G,q=read_terms(system)
        parts=[read_terms(r) for r in source]
        for m,w in zip(source,weights,strict=True):
            close(m['weight'],w)
        for j,out in enumerate((G,q)):
            assert np.allclose(out,sum(w*x[j] for w,x in zip(weights,parts,strict=True)),rtol=0,atol=TOL)
        for j,a in enumerate(('current','history')):
            for (g,v),c in zip(parts,clients(a),strict=True):
                close(2*v[j]-g[j,j],c['q_'+side+'_gain'],TOL)
        ell=np.array([float(system['ell0']),float(system['ell1'])])
        for j,a in enumerate(('current','history')):
            close(ell[j],-float(locks[a]['risk_gain']),TOL)
        for a,r in locks.items():
            gain=weights@np.array([float(c['q_'+side+'_gain']) for c in clients(a)])
            close(gain,r[side+'_gain'],TOL)
            if a in CONTROLS or a in ('W','proj'):
                assert not r[side+'_pred']
                continue
            u=np.array([float(r['alpha']),float(r['beta'])])
            assert min(u)>=0 and max(u)<=1
            close(2*q@u-u@G@u,r[side+'_pred'],TOL)
            close(-ell@u,r['risk_pred'],TOL)
        for name,raw in SOURCES.items():
            if (side=='single')!=(raw=='one_raw'):
                continue
            u=(geometry.common if name=='common' else geometry.solve)(G,q,ell)
            optimum(u,G,q,ell,name=='common')
            check_raw=locks[raw]
            assert ell@u<=TOL
            passed=float(check_raw[side+'_gain'])>TOL and float(check_raw['risk'])<=float(locks['F']['risk'])+TOL
            assert (check_raw['decision']=='accepted')==passed
            assert locks[name]['decision']==check_raw['decision'] and locks[name]['source']==raw
            for key,x in zip(('alpha','beta'),u,strict=True):
                close(check_raw[key],x,1e-9)
                close(locks[name][key],x if passed else 0.,1e-9)
            assert (not passed or target>0)
            for h in HEADS:
                for k in range(10):
                    r=index[h,name,k]
                    ref=index[h,raw if passed else 'F',k]
                    assert all(r[f]==ref[f] for f in r if f!='arm')


def validate_counts(r,base,g):
    d={k:int(r[g+'_'+k]) for k in COUNT}
    b={k:int(base[g+'_'+k]) for k in COUNT}
    assert min(d.values())>=0 and d['n']==b['n']>0
    assert d['hits']+d['stolen']==d['within']<=d['n']
    assert d['stolen']<=d['cross']<=d['n']-d['hits']
    assert d['hits']-b['hits']==d['gained']-d['lost']
    assert d['saved']<=d['gained']<=min(d['hits'],d['n']-b['hits'])
    assert d['sacrificed']<=d['lost']<=min(b['hits'],d['n']-d['hits'])
    assert d['saved']+d['stayed_stolen']<=b['stolen']
    assert d['sacrificed']+d['stayed_stolen']<=d['stolen']
    # Conservation over correct, stolen, and within-group errors.
    correct_to_other=d['lost']-d['sacrificed']
    stolen_to_other=b['stolen']-d['stayed_stolen']-d['saved']
    assert correct_to_other+stolen_to_other<=d['n']-d['within']
    if r['arm']=='F':
        assert not d['gained'] and not d['lost'] and d['stolen']==d['stayed_stolen']
    assert 0<=float(r[g+'_loss'])<float('inf')


def validate_point(table,prior=None):
    s,t=point(table['clients'][0])
    check=by_arm(table['check'])
    index={(r['head'],r['arm'],int(r['slot'])):r for r in table['clients']}
    assert len(index)==len(table['clients'])==len(HEADS)*len(ARMS)*10
    for h in HEADS:
        for a in ARMS:
            pack=[index[h,a,k] for k in range(10)]
            n=sum(int(r['fit'])+int(r['query']) for r in pack)
            assert n==int(check[a]['support_n']) and sum(int(r['fit']) for r in pack)==int(check[a]['fit_n'])
            assert tuple(sum(int(r[g+'_n']) for r in pack) for g in ('old','new'))==SIZES[t]
            for k,r in enumerate(pack):
                ref=index[h,'F',k]
                assert r['fit']==ref['fit'] and r['q_n']==r['query']==ref['query']
                close(r['weight'],(int(r['fit'])+int(r['query']))/n,TOL)
                for g in GROUPS:
                    validate_counts(r,ref,g)
                if h=='rebuilt':
                    validate_counts(r,ref,'temp')
                    assert r['temp_n']==r['v_n']
                    assert all(math.isfinite(float(r[g+'_'+side+'_gain'])) for side in ('dual','single') for g in ('q','v'))
                else:
                    assert not r['temp_n'] and not r['q_dual_gain']
                if check[a]['reuse']:
                    alias=index[h,check[a]['reuse'],k]
                    assert all(alias[col]==r[col] for col in r if col!='arm')
                if prior is not None and a in ('F','W','proj'):
                    old=prior[s,t,h,'F1' if a=='F' else a,k]
                    for g in GROUPS:
                        for col in ('n','hits','within','cross','stolen','fed_lost','fed_gained'):
                            assert old[g+'_'+col]==r[g+'_'+col.removeprefix('fed_')]
                        close(old[g+'_loss'],r[g+'_loss'],1e-7)
            c=check[a]
            assert int(c['train_steps'])==0 and float(c['ref_loss_max_abs'])<=1e-7
            assert max(float(c[k]) for k in ('max_abs_reference','max_projector','fit_error','support_error'))<=1e-5
            assert float(c['reverse_error'])<1e-8 and min(int(c[x]) for x in ('fit_min','support_min'))>0
            if a not in ('W','proj'):
                assert max(float(c[k]) for k in ('max_ec_error','max_eh_error'))<=1e-5
            if c['direction']=='paired':
                assert float(c['regression_gain'])>=-1.e-7*float(check['F']['regression_loss'])
    geo,=table['geometry']
    assert int(geo['active'])==sum(int(m['dim']) for m in table['modes'])<=768
    assert len({(m['block'],m['index']) for m in table['modes']})==len(table['modes'])
    close(geo['tangent2'],sum(float(m['tangent2']) for m in table['modes']))
    assert int(geo['current_tokens'])%int(check['F']['support_n'])==0
    patches=int(geo['current_tokens'])//int(check['F']['support_n'])
    assert int(geo['history_tokens'])==int(geo['history_images'])*patches
    if geo['tangent_share']:
        close(geo['tangent_share'],float(geo['tangent2'])/float(geo['u2']))
    assert float(geo['regression_formula_rel'])<=1e-5 and float(geo['fp32_anchor_abs'])<=1e-6
    if int(geo['active'])==768:
        close(sum(float(m['u2']) for m in table['modes'])/float(geo['u2']),1,1e-6)
        f2=np.array([float(m['f2']) for m in table['modes']])
        h=np.array([float(m['h']) for m in table['modes']])
        close(f2.sum()/float(check['F']['ec']),1,1e-6)
        close((h@f2)/float(check['F']['eh']),1,1e-6)
    for m in table['modes']:
        assert 0<float(m['phi_deg'])<=90.000001
        close(m['eta'],1/(1+float(m['h'])))
    for r in table['lock']:
        if not r['alpha']:
            continue
        u,v=float(r['alpha']),float(r['beta'])
        angles=np.array([float(m['phi_deg'])*(u*float(m['eta'])+v*(1-float(m['eta']))) for m in table['modes']])
        close(check[r['arm']]['angle_mean_deg'],np.mean(angles))
        close(check[r['arm']]['angle_med_deg'],np.median(angles))
        if int(geo['active'])==768:
            # Squared chord length in the two metrics, independent of tangent sign.
            chord=4*f2*np.sin(np.radians(angles)/2)**2
            close(np.sqrt(chord.sum()/f2.sum()),check[r['arm']]['dc_ratio'],1e-5)
            close(np.sqrt((h@chord)/(h@f2)),check[r['arm']]['dh_ratio'],1e-5)
    validate_decisions(table,index)
    return index


def validate(tables,reference=None,points=POINTS):
    prior=None
    if reference:
        prior={(*point(r),r['head'],r['arm'],int(r['slot'])):r for r in load(reference)}
    grouped=group_by_point(tables,points)
    for pt,table in grouped.items():
        validate_point(table,prior)
    if len(points)==6:
        assert sorted(int(r['seed']) for r in tables['end'])==[0,1]
        for r in tables['end']:
            assert int(r['train_steps'])==0 and int(r['test_loaded'])==sum(map(sum,SIZES.values()))
            assert max(float(r[k]) for k in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'))<=1e-5
    return grouped
