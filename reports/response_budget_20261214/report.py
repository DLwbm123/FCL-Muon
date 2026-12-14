"""Reproduce all comparisons from the released, non-identifying counts."""
import csv
from collections import defaultdict
import math
from pathlib import Path
from statistics import mean
import sys
from solve import ARMS, HEADS, SCALARS, GROUPS, select

POINTS=tuple((s,t) for s in (0,1) for t in (2,5,10))
ALL=(*ARMS,'Qmatch')
EPS=1.e-9
SIZES={2:(543,716),5:(2498,620),10:(5529,471)}


def value(s):
    if s=='':
        return None
    try:
        return int(s)
    except ValueError:
        try:
            x=float(s)
        except ValueError:
            return s
        assert math.isfinite(x)
        return x


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return [{k:value(v) for k,v in row.items()} for row in csv.DictReader(f)]


def write(path,table):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(table)


def key(r):
    return r['seed'],r['stage']


def label(p):
    return f'{p[0]}_{p[1]:02d}'


def armkey(r):
    return key(r),r['head'],r['arm']


def index(rows,which):
    answer={which(r):r for r in rows}
    assert len(answer)==len(rows)
    return answer


def split(table,which):
    result=defaultdict(list)
    for r in table:
        result[which(r)].append(r)
    return result


def geometry(checks,blocks,modes,points):
    c=index(checks,lambda r:(key(r),r['arm']))
    b=split(blocks,lambda r:(key(r),r['arm']))
    m=split(modes,key)
    assert len(c)==len(b)==len(points)*len(ARMS)
    assert set(m)==set(points)
    for p in points:
        assert len(m[p])==len({(r['block'],r['mode']) for r in m[p]})==768
        target=c[p,'F']
        d=c[p,'D']
        for a in ARMS:
            x=c[p,a]
            assert x['train_steps']==0
            assert max(x[k] for k in ('match_error','direct_error','normal_error','max_abs_reference',
                                      'max_projector','scale_error','solver_error'))<=1.e-5
            assert x['ref_loss_max_abs']<=1.e-7 and x['min_eigen']>0
            assert (x['old_test'],x['new_test'])==SIZES[p[1]]
            assert sorted(r['block'] for r in b[p,a])==list(range(24))
            for name,field in [('step2','norm_BA'),('loss','loss'),('history','eh'),('current','ec')]:
                lhs=sum(r[name] for r in b[p,a])
                rhs=x[field]**(2 if name=='step2' else 1)
                assert math.isclose(lhs,rhs,rel_tol=1.e-8,abs_tol=1.e-12)
            for field,ratio in [('norm_BA','norm_ratio'),('ec','current_ratio'),('eh','history_ratio')]:
                assert abs(x[field]/target[field]-x[ratio])<=1.e-8
        assert abs(c[p,'M']['norm_ratio']-1)<1.e-5
        assert abs(c[p,'C']['current_ratio']-1)<1.e-5
        assert abs(c[p,'Y']['ec']/d['ec']-1)<1.e-5
        assert abs(c[p,'H']['history_ratio']-1)<1.e-5
        assert d['multiplier']>=0 and d['history_ratio']<=1+1.e-5
        if d['multiplier']>0:
            assert abs(1-d['history_ratio'])<=1.e-5
        assert d['loss']<=c[p,'H']['loss']*(1+1.e-5)
        assert d['loss']>=c[p,'W']['loss']/(1+1.e-5)
        for row in m[p]:
            assert abs(row['factor']-1/(1+row['h']*d['multiplier']))<=1.e-10
        for field,exponent in [('ec',0),('eh',1)]:
            exp=sum(r['current_unconstrained']*r['factor']**2*r['h']**exponent for r in m[p])
            assert abs(exp/d[field]-1)<=1.e-5
        for tag in ('L','T'):
            original={(a,r['block']):r for a in ('F','W') for r in b[p,a]}
            for row in b[p,tag]:
                which='W' if (tag=='L')==(row['block']<22) else 'F'
                ref=original[which,row['block']]
                for k in ('current','history','step2','loss'):
                    assert math.isclose(row[k],ref[k],rel_tol=1.e-9,abs_tol=1.e-12)
    return c


def combine(clients,locks,check,points):
    data=index(clients,lambda r:(*armkey(r),r['slot']))
    locked=index(locks,armkey)
    assert len(data)==len(locked)*10==len(points)*len(HEADS)*len(ARMS)*10
    result={}
    for p in points:
        for h in HEADS:
            choices={a:locked[p,h,a]['q_hits'] for a in ARMS}
            selected=select(choices,{a:check[p,a] for a in ARMS})
            for a in ARMS:
                lock=locked[p,h,a]
                assert lock['selected']==selected and lock['read_test']==0
                assert lock['multiplier']==check[p,a]['multiplier'] and lock['scale']==check[p,a]['scale']
                records=[data[p,h,a,k] for k in range(10)]
                assert abs(sum(r['weight'] for r in records)-1.)<1.e-10
                assert sum(r['fit'] for r in records)==check[p,a]['fit_n']
                assert sum(r['query'] for r in records)==lock['q_n']
                row=dict(seed=p[0],stage=p[1],head=h,arm=a,selected=selected)
                for g in GROUPS:
                    fields=['n','hits','within','stolen','cross','start_lost','start_gained',
                            'kept','fed_lost','fed_gained']
                    for r in records:
                        k=r['slot']
                        assert r['selected']==selected and r['query']==r['q_n']
                        assert abs(r['weight']-(r['fit']+r['query'])/check[p,a]['support_n'])<1.e-12
                        r0=data[p,h,'start',k]
                        f=data[p,h,'F',k]
                        n=r[g+'_n']
                        assert n==f[g+'_n']==r0[g+'_n'] and n>0
                        hits=r[g+'_hits']
                        assert 0<=hits<=r[g+'_within']<=n
                        assert r[g+'_within']-hits==r[g+'_stolen']<=r[g+'_cross']<=n-hits
                        assert r[g+'_kept']+r[g+'_start_gained']==hits
                        assert r[g+'_kept']+r[g+'_start_lost']==r0[g+'_hits']
                        assert hits-f[g+'_hits']==r[g+'_fed_gained']-r[g+'_fed_lost']
                    for field in fields:
                        name=g+'_'+field
                        row[name]=sum(r[name] for r in records)
                    for field,metric in [('hits','acc'),('within','within_pct'),
                                         ('stolen','stolen_pct'),('cross','cross_pct')]:
                        row[g+'_'+metric]=100*row[g+'_'+field]/row[g+'_n']
                    row[g+'_loss']=sum(r[g+'_n']*r[g+'_loss'] for r in records)/row[g+'_n']
                assert row['q_hits']==lock['q_hits']
                assert (row['old_n'],row['new_n'])==SIZES[p[1]]
                row['old_retention']=100*row['old_kept']/(row['old_kept']+row['old_start_lost'])
                row['all_seen']=100*(row['old_hits']+row['new_hits'])/(row['old_n']+row['new_n'])
                row['v_lowest']=min(100*r['v_hits']/r['v_n'] for r in records)
                row['v_lowest_gain']=min(r['v_R'] for r in records)
                result[p,h,a]=row
            result[p,h,'Qmatch']=dict(result[p,h,selected],arm='Qmatch')
    return result


def check_flows(flows,cohorts,table,points):
    src=split(cohorts,armkey)
    items=index(flows,lambda x:(*armkey(x),x['reference'],x['group']))
    assert len(src)==len(points)*len(ARMS)*len(HEADS) and len(items)==12*len(src)
    for p in points:
        for h in HEADS:
            for a in ARMS:
                now=table[p,h,a]
                subset=src[p,h,a]
                assert sorted(x['source'] for x in subset)==list(range(1,p[1]))
                for field,k in [('n','samples'),('hits','hits'),('kept','kept'),('within','within')]:
                    assert sum(x[k] for x in subset)==now['old_'+field]
                assert sum(x['start_hits'] for x in subset)==table[p,h,'start']['old_hits']
                for g in ('v','old','new'):
                    for arm in ('F','W','H','D'):
                        ref=table[p,h,arm]
                        x=items[p,h,a,arm,g]
                        assert x['n']==now[g+'_n']==ref[g+'_n']
                        for i,tag in enumerate('HJI'):
                            def freq(r):
                                return [r[g+'_hits'],r[g+'_stolen'],r[g+'_n']-r[g+'_within']][i]
                            assert sum(x[tag+'_to_'+k] for k in 'HJI')==freq(ref)
                            assert sum(x[k+'_to_'+tag] for k in 'HJI')==freq(now)
                        if arm=='F':
                            assert x['H_to_J']+x['H_to_I']==now[g+'_fed_lost']
                            assert x['J_to_H']+x['I_to_H']==now[g+'_fed_gained']
                        if arm==a:
                            assert sum(x[k+'_to_'+k] for k in 'HJI')==x['n']
                        assert x['kept_W_rescues']<=table[p,h,'W'][g+'_fed_gained']
                        assert x['recovered_W_losses']<=table[p,h,'W'][g+'_fed_lost']


METRICS=('v_acc','new_acc','old_acc','old_retention','all_seen','old_within_pct',
         'old_cross_pct','old_stolen_pct','new_within_pct','new_cross_pct','new_stolen_pct',
         'v_stolen_pct','q_acc','v_lowest','v_lowest_gain','v_loss','new_loss','old_loss')
COUNTS=('v_hits','new_hits','old_hits','old_start_lost','old_start_gained','old_kept',
        'new_fed_lost','new_fed_gained','old_fed_lost','old_fed_gained')
AGAINST=('F','W','M','C','H','Y','Qmatch')
COMPARISONS=[('D',a) for a in AGAINST]+[('W','L'),('T','F')]+[
               (a,'F') for a in ('W','M','C','H','Y','L','Qmatch')]


def differences(table,points):
    rows=[]
    for p in points:
        for h in HEADS:
            for a,b in COMPARISONS:
                l,r=table[p,h,a],table[p,h,b]
                rec=dict(seed=p[0],stage=p[1],head=h,arm=a,against=b,selected=l['selected'])
                rec.update({k:l[k]-r[k] for k in (*METRICS,*COUNTS)})
                rec['v_abs']=abs(rec['v_acc'])
                assert abs(rec['old_acc']-rec['old_within_pct']+rec['old_stolen_pct'])<1.e-8
                assert rec['old_hits']==rec['old_start_gained']-rec['old_start_lost']
                rows.append(rec)
            terms=[table[p,h,a] for a in ('W','L','T','F')]
            delta={k:terms[0][k]-terms[1][k]-terms[2][k]+terms[3][k] for k in (*METRICS,*COUNTS)}
            rows.append(dict(seed=p[0],stage=p[1],head=h,arm='interaction',against='',
                             selected=terms[0]['selected'],**delta,v_abs=None))
    return rows


def reduce_group(rows):
    return {**{k:mean(r[k] for r in rows) for k in METRICS},
            **{k:sum(r[k] for r in rows) for k in COUNTS}}


def summaries(table,deltas):
    summary=[]
    effects=[]
    for kind,group in [('all',POINTS),('seed0',POINTS[:3]),('seed1',POINTS[3:])]+[
                       ('T'+str(t),[p for p in POINTS if p[1]==t]) for t in (2,5,10)]:
        for h in HEADS:
            meta=dict(sample=kind,points=len(group),head=h)
            for arm in ALL:
                rows=[table[p,h,arm] for p in group]
                summary.append(dict(**meta,arm=arm,**reduce_group(rows)))
            for a,b in COMPARISONS+[('interaction','')]:
                rows=[r for r in deltas if key(r) in group and (r['head'],r['arm'],r['against'])==(h,a,b)]
                assert len(rows)==len(group)
                e=dict(**meta,arm=a,against=b,**reduce_group(rows))
                for k in ('old_acc','new_acc','old_retention','all_seen','v_acc'):
                    e[k+'_positive']=sum(r[k]>EPS for r in rows)
                    e[k+'_tie']=sum(abs(r[k])<=EPS for r in rows)
                e['v_mae']=mean(abs(r['v_acc']) for r in rows)
                e['v_close']=sum(abs(r['v_acc'])<=.30+EPS for r in rows)
                effects.append(e)
    return summary,effects


def gates(effects):
    d={(r['head'],r['against']):r for r in effects if r['sample']=='all' and r['arm']=='D'}
    for h in HEADS:
        for ref in ('H','C','M','Y','W','Qmatch'):
            r=d[h,ref]
            matched=(r['v_mae']<=.15+EPS and r['v_close']>=5)
            old=(r['old_acc']>=.20-EPS and r['old_acc_positive']>=4)
            new=(r['new_acc']>=-.20-EPS)
            total=d[h,'F']['all_seen']
            yield dict(head=h,primary=int(h=='rebuilt' and ref=='H'),arm='D',against=ref,
                    v_mean=r['v_acc'],v_mae=r['v_mae'],v_close=r['v_close'],matched=int(matched),
                    old_pp=r['old_acc'],old_positive=r['old_acc_positive'],old_pass=int(old),
                    retention_pp=r['old_retention'],new_pp=r['new_acc'],new_pass=int(new),
                    all_vs_control_pp=r['all_seen'],all_vs_F_pp=total,all_pass=int(total>EPS),
                    joint=int(matched and old and new and total>EPS))


def pair_clients(clients):
    data=index(clients,lambda r:(*armkey(r),r['slot']))
    for p in POINTS:
        for h in HEADS:
            for k in range(10):
                d=data[p,h,'D',k]
                row=dict(seed=p[0],stage=p[1],head=h,slot=k,weight=d['weight'])
                for g in GROUPS:
                    row[g+'_n']=d[g+'_n']
                for other in AGAINST:
                    ref=data[p,h,d['selected'] if other=='Qmatch' else other,k]
                    yield dict(**row,against=other,selected=d['selected'],
                        **{k2:d[k2]-ref[k2] for k2 in [
                          'q_hits','v_hits','v_loss','old_hits','old_within','old_cross','old_stolen',
                          'old_start_lost','old_start_gained','new_hits','new_within','new_cross','new_stolen']},
                        **{g+'_pp':100*(d[g+'_hits']-ref[g+'_hits'])/d[g+'_n'] for g in GROUPS})


def overlap(flows,table,points=POINTS):
    """Paired test outcomes in four disjoint strata defined by FedAvg and W."""
    rows=index([f for f in flows if f['reference']=='F'],lambda x:(*armkey(x),x['group']))
    for p in points:
        for head in HEADS:
            for group in ('v','new','old'):
                def count(arm,k):
                    return table[p,head,arm][group+'_'+k]
                w_only=count('W','fed_gained')
                f_only=count('W','fed_lost')
                both=count('F','hits')-f_only
                neither=count('F','n')-both-f_only-w_only
                assert min(both,f_only,w_only,neither)>=0
                for arm in ALL:
                    a=table[p,head,arm]['selected'] if arm=='Qmatch' else arm
                    x=rows[p,head,a,group]
                    keep=x['kept_W_rescues']
                    regain=x['recovered_W_losses']
                    broken=x['broke_common']
                    extra=count(arm,'fed_gained')-keep
                    assert 0<=keep<=w_only and 0<=regain<=f_only
                    assert 0<=broken<=both and 0<=extra<=neither
                    assert both-broken+regain+keep+extra==count(arm,'hits')
                    assert f_only-regain+broken==count(arm,'fed_lost')
                    assert both-broken+regain==x['H_to_H']
                    if arm in ('F','W'):
                        assert keep==(w_only if arm=='W' else 0)
                        assert regain==(f_only if arm=='F' else 0)
                        assert broken==extra==0
                    yield dict(seed=p[0],stage=p[1],head=head,group=group,arm=arm,
                            W_only=w_only,kept_W_only=keep,F_only=f_only,recovered_F_only=regain,
                            both=both,lost_both=broken,neither=neither,gained_neither=extra,
                            hits=count(arm,'hits'),net_vs_F=count(arm,'hits')-count('F','hits'))


def headroom(table):
    """Extra descriptive decomposition. Never used in gates or selection."""
    for head in HEADS:
        for p in POINTS:
            d=table[p,head,'D']
            for ref in AGAINST:
                b=table[p,head,ref]
                n=b['old_n']
                kept=100*(d['old_kept']-b['old_kept'])/n
                corrected=100*(d['old_start_gained']-b['old_start_gained'])/n
                upper=100*b['old_start_lost']/n
                assert abs(kept+corrected-(d['old_acc']-b['old_acc']))<1.e-9
                assert kept<=upper+1.e-9
                yield dict(seed=p[0],stage=p[1],head=head,arm='D',against=ref,
                    old_n=n,start_hits=table[p,head,'start']['old_hits'],
                    ref_lost=b['old_start_lost'],ref_corrected=b['old_start_gained'],
                    D_lost=d['old_start_lost'],D_corrected=d['old_start_gained'],
                    kept_contribution_pp=kept,correction_contribution_pp=corrected,
                    old_pp=kept+corrected,retention_only_bound_pp=upper)


def response_tables(checks,modes):
    metrics=('norm_BA','norm_ratio','current_ratio','history_ratio',
             'fit_reduction_pct','max_operator','support_shift')
    summary=[dict(arm=a,**{k:mean(checks[p,a][k] for p in POINTS) for k in metrics})
             for a in ARMS]
    bands=[]
    for p,rows in split(modes,key).items():
        # Form the same four descriptive bands within every block. No decisions use them.
        bins=defaultdict(list)
        for block in split(rows,lambda r:r['block']).values():
            assert sorted(r['mode'] for r in block)==list(range(32))
            for i,r in enumerate(sorted(block,key=lambda m:m['h'])):
                bins[i//8+1].append(r)
        for rank,group in sorted(bins.items()):
            assert len(group)==24*8
            history=lambda r:r['h']*r['current_unconstrained']
            free=sum(history(r) for r in group)
            deployed=sum(history(r)*r['factor']**2 for r in group)
            bands.append(dict(seed=p[0],stage=p[1],band=rank,count=len(group),
                       mean_h=mean(r['h'] for r in group),
                       mean_factor=mean(r['factor'] for r in group),
                       W_history=free,D_history=deployed,
                       H_history=free*checks[p,'H']['scale']**2))
    return summary,bands


def analyze(src,dest):
    t={k:read(src/(k+'.csv')) for k in ('LOCK','CHECK','MODES','BLOCKS','FLOWS','CLIENTS','COHORTS','END')}
    assert sorted(r['seed'] for r in t['END'])==[0,1]
    for r in t['END']:
        assert r['train_steps']==0 and r['test_loaded']==10377
        assert max(r[k] for k in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'))<=1.e-5
    checks=geometry(t['CHECK'],t['BLOCKS'],t['MODES'],POINTS)
    table=combine(t['CLIENTS'],t['LOCK'],checks,POINTS)
    check_flows(t['FLOWS'],t['COHORTS'],table,POINTS)
    dif=differences(table,POINTS)
    summary,effects=summaries(table,dif)
    tests=list(gates(effects))
    response,bands=response_tables(checks,t['MODES'])
    for name,rows in [('BY_POINT',list(table.values())),('PAIRS',dif),('SUMMARY',summary),
                      ('EFFECTS',effects),('GATE',tests),('GEOMETRY',response),
                      ('SPECTRUM',bands),('CLIENT_PAIRS',list(pair_clients(t['CLIENTS']))),
                      ('OVERLAP',list(overlap(t['FLOWS'],table))),
                      ('HEADROOM',list(headroom(table)))]:
        write(dest/(name+'.csv'),rows)
    print('Primary comparison',tests[0])


if __name__=='__main__':
    src=Path(__file__).resolve().parent
    analyze(src,Path(sys.argv[1]) if len(sys.argv)>1 else src)
