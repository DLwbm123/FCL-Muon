"""Regenerate the published comparisons and protocol decisions from aggregate records."""
import argparse
from pathlib import Path
from statistics import fmean

import numpy as np

import ordering
from decompose import choices, flows, boundary
from criteria import HEADS, GROUPS, ARMS, POINTS, SOURCES, EPS, TOL, gates
from validation import source, validate, by_arm, save, COUNT

HERE=Path(__file__).resolve().parent
REPORTS=('q','v','old','new','temp')
METRICS=('all_seen','balanced','old_retention')+tuple(
    g+'_'+k for g in GROUPS for k in ('acc','within_pct','cross_pct','stolen_pct'))
COUNTS=tuple(g+'_'+k for g in GROUPS for k in COUNT)
VALUES=('v_loss','old_loss','new_loss','v_min_delta','v_mean_delta','v_worst_acc')
DELTAS=('all_seen','old_acc','new_acc','v_acc','old_stolen_pct','new_stolen_pct',
        'v_stolen_pct','old_cross_pct','new_cross_pct','v_cross_pct','old_within_pct','new_within_pct')
PANEL=('F','W','common','shuffle','one_side','raw','arc','flip')


def numeric(x):
    return float(x) if x!='' else None


def stats(rows,g):
    n=sum(int(r[g+'_n']) for r in rows)
    vals={key:sum(int(r[g+'_'+key]) for r in rows) for key in COUNT}
    vals['acc']=100*vals['hits']/n
    for k in ('within','cross','stolen'):
        vals[k+'_pct']=100*vals[k]/n
    vals['loss']=sum(float(r[g+'_loss'])*int(r[g+'_n']) for r in rows)/n
    return {g+'_'+k:v for k,v in vals.items()}


def observations(groups):
    results,clients=[],[]
    for (s,t),table in groups.items():
        locks,checks=by_arm(table['lock']),by_arm(table['check'])
        lookup={(r['head'],r['arm'],int(r['slot'])):r for r in table['clients']}
        for h in HEADS:
            for a in ARMS:
                r=locks[a]
                parts=[lookup[h,a,k] for k in range(10)]
                ref=[lookup[h,'F',k] for k in range(10)]
                deltas=[]
                for now,base in zip(parts,ref,strict=True):
                    col={k:numeric(now[k]) for k in ('q_dual_gain','q_single_gain','v_dual_gain','v_single_gain')}
                    v=dict(seed=s,stage=t,head=h,arm=a,slot=int(now['slot']),weight=float(now['weight']),**col)
                    for g in GROUPS:
                        before,after=stats([base],g),stats([now],g)
                        v[g+'_n']=after[g+'_n']
                        v[g+'_net']=after[g+'_hits']-before[g+'_hits']
                        for name in ('acc','within_pct','cross_pct','stolen_pct'):
                            k=g+'_'+name
                            v[k+'_pp']=after[k]-before[k]
                        v[g+'_loss_reduction']=before[g+'_loss']-after[g+'_loss']
                        for name in ('gained','lost','saved','sacrificed','stayed_stolen'):
                            v[g+'_'+name]=after[g+'_'+name]
                    v['all_seen_pp']=100*(v['old_net']+v['new_net'])/(v['old_n']+v['new_n'])
                    v['both_stolen_down']=int(v['new_stolen_pct_pp'] < -EPS and v['old_stolen_pct_pp'] < -EPS)
                    clients.append(v)
                    deltas.append(v['v_acc_pp'])
                item=dict(seed=s,stage=t,head=h,arm=a,alpha=numeric(r['alpha']),beta=numeric(r['beta']),
                    decision=r['decision'],reuse=checks[a]['reuse'],
                    dual_gain=numeric(r['dual_gain']),single_gain=numeric(r['single_gain']),
                    risk_gain=numeric(r['risk_gain']))
                for g in REPORTS:
                    tmp=stats(parts,g) if h=='rebuilt' or g!='temp' else dict.fromkeys(stats(parts,'v'))
                    if h=='frozen' and g=='temp':
                        tmp={k.replace('v_','temp_',1):None for k in tmp}
                    item.update(tmp)
                old_hits=sum(int(z['old_hits']) for z in ref)
                item.update(all_seen=100*(item['old_hits']+item['new_hits'])/(item['old_n']+item['new_n']),
                            balanced=(item['old_acc']+item['new_acc'])/2,
                            old_retention=100*(1-item['old_lost']/old_hits),
                            v_min_delta=min(deltas),v_mean_delta=fmean(deltas),
                            v_worst_acc=min(stats([c],'v')['v_acc'] for c in parts),
                            v_down=sum(x < -EPS for x in deltas),v_up=sum(x>EPS for x in deltas))
                for g in ('q','v'):
                    for side in ('dual','single'):
                        out=g+'_'+side
                        item[out]=sum(float(c['weight'])*float(c[out+'_gain']) for c in parts) if h=='rebuilt' else None
                results.append(item)
    return results,clients


def compare(rows):
    lookup={(r['seed'],r['stage'],r['head'],r['arm']):r for r in rows}
    paired=[]
    for r in rows:
        s,t,h,a=(r[x] for x in ('seed','stage','head','arm'))
        for b in (PANEL if a=='mgsa' else ('F',)):
            ref=lookup[s,t,h,b]
            d={k:r[k]-ref[k] for k in METRICS}
            joint=lambda label: int(all(d[g+'_'+label] < -EPS for g in ('old','new')))
            pair=dict(seed=s,stage=t,head=h,arm=a,reference=b,**d,
                both_stolen_down=joint('stolen_pct'),both_cross_down=joint('cross_pct'),
                both_acc_up=int(d['old_acc']>EPS and d['new_acc']>EPS))
            for g in GROUPS:
                pair[g+'_net']=r[g+'_hits']-ref[g+'_hits']
                pair[g+'_stolen_delta']=r[g+'_stolen']-ref[g+'_stolen']
                pair[g+'_cross_delta']=r[g+'_cross']-ref[g+'_cross']
                assert abs(d[g+'_acc']-(d[g+'_within_pct']-d[g+'_stolen_pct']))<1e-9
            paired.append(pair)
    return paired


def summarize(rows,paired,starts):
    out,panels=[],[]
    for h in HEADS:
        for a in ARMS:
            data=[r for r in rows if r['head']==h and r['arm']==a]
            assert len(data)==len(starts)
            item=dict(head=h,arm=a,points=len(data))
            for k in (*METRICS,*VALUES):
                item[k]=fmean(r[k] for r in data)
            for k in (*COUNTS,'v_up','v_down'):
                item[k]=sum(r[k] for r in data)
            out.append(item)
        keys=list(dict.fromkeys((r['arm'],r['reference']) for r in paired if r['head']==h))
        for a,b in keys:
            data=[r for r in paired if r['head']==h and r['arm']==a and r['reference']==b]
            assert len(data)==len(starts)
            for scope in ('all','s0','s1','T2','T5','T10'):
                sub=[r for r in data if scope in ('all','s'+str(r['seed']),'T'+str(r['stage']))]
                if not sub:
                    continue
                entry=dict(head=h,arm=a,reference=b,scope=scope,points=len(sub))
                for k in METRICS:
                    entry[k]=fmean(r[k] for r in sub)
                for k in DELTAS:
                    entry[k+'_up']=sum(r[k]>EPS for r in sub)
                    entry[k+'_down']=sum(r[k] < -EPS for r in sub)
                for k in ('both_stolen_down','both_cross_down','both_acc_up'):
                    entry[k]=sum(r[k] for r in sub)
                for g in GROUPS:
                    for k in ('net','stolen_delta','cross_delta'):
                        entry[g+'_'+k]=sum(r[g+'_'+k] for r in sub)
                panels.append(entry)
    return out,panels


def rotations(groups):
    rows=[]
    for (s,t),table in groups.items():
        geo,=table['geometry']
        rec,lock=by_arm(table['check']),by_arm(table['lock'])
        sys,=[r for r in table['system'] if r['side']=='dual']
        row=dict(**geo,q_target=sys['target'],score_cos=sys['cosine'],score_cond=sys['cond'])
        for name in ('eta','phi_deg','shuffle_cos'):
            x=[float(r[name]) for r in table['modes'] if r[name]!='']
            for p in (5,25,50,75,95):
                row[name+'_p'+str(p)]=np.percentile(x,p) if x else None
        for a in ('mgsa','common','raw','one_side','arc','shuffle','W'):
            for k in ('alpha','beta','decision'):
                row[a+'_'+k]=lock[a][k]
            for k in ('angle_med_deg','angle_mean_deg','dc_ratio','dh_ratio'):
                row[a+'_'+k]=rec[a][k]
            for k in ('sv_max_BA','norm_BA','regression_loss'):
                row[a+'_'+k+'_ratio']=float(rec[a][k])/float(rec['F'][k])
        for k in ('max_ec_error','max_eh_error','match_c','match_h'):
            row[k]=max(float(v[k]) for a,v in rec.items() if a not in ('W','proj') and v[k])
        # Exact pre-cast separation of two candidates on the same paired arc.
        def angles(a):
            u,v=float(lock[a]['alpha']),float(lock[a]['beta'])
            return np.array([float(m['phi_deg'])*(v+(u-v)*float(m['eta'])) for m in table['modes']])
        f2=np.array([float(m['f2']) for m in table['modes']])
        hist=np.array([float(m['h']) for m in table['modes']])
        for a in ('common','one_side','arc'):
            diff=np.abs(angles('mgsa')-angles(a))
            chord=4*f2*np.sin(np.radians(diff)/2)**2
            row['vs_'+a+'_median_deg']=np.median(diff)
            row['vs_'+a+'_max_deg']=np.max(diff)
            row['vs_'+a+'_dc']=np.sqrt(chord.sum()/float(rec['F']['ec']))
            row['vs_'+a+'_dh']=np.sqrt((hist@chord)/float(rec['F']['eh']))
        rows.append(row)
    return rows


def verdict(panels,summary):
    main={(r['scope'],r['reference']):r for r in panels if r['head']=='rebuilt' and r['arm']=='mgsa'}
    f=main['all','F']
    x=dict(seed0=main['s0','F']['all_seen'],seed1=main['s1','F']['all_seen'],
           old=f['old_acc'],new=f['new_acc'],v_wins=f['v_stolen_pct_down'],
           old_stolen=f['old_stolen_pct'],new_stolen=f['new_stolen_pct'],
           vs_common=main['all','common']['all_seen'],vs_shuffle=main['all','shuffle']['all_seen'])
    lookup={(r['signal'],r['outcome']):r for r in summary if r['scope']=='fixed'}
    y=[lookup[a,'v_stolen_reduction'] for a in ('dual','single')]
    z=lookup['risk','old_stolen_reduction']
    result=gates(x,y,z)
    values=dict(**x,dual=y[0]['concordance'],old_proxy=z['concordance'],
                beats_one=y[0]['concordance']-y[1]['concordance'] if all(r['informative'] for r in y) else None)
    return [dict(test=k,value=values.get(k),passed=int(v)) for k,v in result.items()]


def analyze(tables,points=POINTS,reference=None):
    groups=validate(tables,reference,points)
    results,clients=observations(groups)
    pairs=compare(results)
    summary,panels=summarize(results,pairs,points)
    rows={pt:{r['arm']:r for r in results if r['head']=='rebuilt' and (r['seed'],r['stage'])==pt}
          for pt in points}
    signals,order,pred,local=ordering.evaluate(rows,clients)
    transitions,total_flows=flows(results)
    out=dict(by_point=results,client_pairs=clients,pairs=pairs,summary=summary,effects=panels,
             rotation=rotations(groups),signals=signals,ordering=order,prediction=pred,client_order=local,
             flows=transitions,flow_totals=total_flows,selection=choices(groups,results),
             boundary=boundary(groups))
    if len(points)==6:
        out['gate']=verdict(panels,pred)
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,help='Directory of named aggregate shards')
    parser.add_argument('--output',type=Path,default=HERE)
    parser.add_argument('--prior',type=Path,help='Optional earlier study CLIENTS table')
    args=parser.parse_args()
    assert __debug__ and len(POINTS)==6
    tables=source(args.raw,HERE)
    derived=analyze(tables,reference=args.prior)
    if args.raw:
        for key,rows in tables.items():
            save(args.output,key.upper()+'.csv',rows)
    for key,rows in derived.items():
        save(args.output,key.upper()+'.csv',rows)
    print('checked',len(tables['clients']),'client rows,',len(tables['modes']),'modes')
    for r in derived['gate']:
        print(r['test'],r['value'],r['passed'])


if __name__=='__main__':
    main()
