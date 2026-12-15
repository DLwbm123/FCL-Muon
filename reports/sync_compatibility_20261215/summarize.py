"""Recompute paired metrics and decisions from the public counts with stdlib."""
from collections import defaultdict
import math
from pathlib import Path
from statistics import mean

from assemble import read, write
from prepare import build, FIELDS

BASE = Path(__file__).resolve().parent
CELLS = ('actual','center','scatter','joint','full')
MODES = ('oat64','equal_weight')
METRICS = ('aia2','aia10','last','old','new','old_within','new_within','old_to_new',
           'new_to_old','old_contribution','new_contribution')
DRIFT = ('raw_rms','residual_rms','old_ratio','client_ratio','random_ratio','conditional_ratio',
         'p','q','client_raw_rms','client_residual_rms','macro_client_ratio')


def tag(r):
    return r['dataset'],r['basis'],int(r['seed']),r['arm']


def check_counts(folder,preview=False):
    refs=build()
    counts=defaultdict(dict)
    for r in read(folder/'PER_STAGE.csv'):
        k=tag(r)
        t=int(r['stage'])
        cell=r['cell']
        target=refs[(*k,t)]
        d={f:int(r[f]) for f in (*FIELDS, 'new_within_hits','old_gain','old_loss','new_gain','new_loss')}
        assert all(val>=0 for val in d.values())
        assert d['samples']==d['old_n']+d['new_n']==target['samples']
        assert d['hits']==d['old_hits']+d['new_hits']
        for g in ('old','new'):
            assert d[g+'_n']==target[g+'_n']
            assert d[g+'_hits']<=d[g+'_within_hits']<=d[g+'_n']
            assert d[g+'_gain']-d[g+'_loss']==d[g+'_hits']-target[g+'_hits']
        if cell=='actual' or t==1:
            assert all(d[f]==target[f] for f in FIELDS)
        if cell=='actual':
            assert not any(d[g+'_'+v] for g in ('old','new') for v in ('gain','loss'))
        if cell=='joint' and 'joint_hits' in target:
            assert all(d[f]==target['joint_'+f] for f in FIELDS[:6])
        assert (cell,t) not in counts[k]
        counts[k][cell,t]=d
    checks=read(folder/'CHECKS.csv')
    assert len(counts)==len(checks) and {tag(r) for r in checks}==set(counts)
    assert preview or (len(checks)==16 and sum(int(c['joint_checked']) for c in checks)==70)
    for r in checks:
        assert int(r['stages_matched'])==10 and float(r['max_fold_check'])<1e-5
        assert r['source'] in ('cache','factors')
        if r['source']=='factors':
            assert float(r['terminal_abs'])==0
        else:
            assert r['terminal_abs']=='' and tag(r) in [('ir','rrs',s,'adamw') for s in (0,1)]
        assert set(counts[tag(r)])=={(cell,t) for cell in CELLS for t in range(1,11)}
    return counts


def classification(counts):
    table={}
    for key,d in counts.items():
        for c in CELLS:
            def rate(t,field='hits',denom='samples'):
                return 100*d[c,t][field]/d[c,t][denom]
            def avg(field='hits',denom='samples'):
                return mean(rate(t,field,denom) for t in range(2,11))
            row=dict(aia2=avg(),aia10=mean(rate(t) for t in range(1,11)),last=rate(10),
                     old=avg('old_hits','old_n'),new=avg('new_hits','new_n'),
                     old_within=avg('old_within_hits','old_n'),new_within=avg('new_within_hits','new_n'),
                     old_to_new=avg('old_to_new','old_n'),new_to_old=avg('new_to_old','new_n'),
                     old_contribution=avg('old_hits'),new_contribution=avg('new_hits'))
            assert abs(row['old_contribution']+row['new_contribution']-row['aia2'])<1e-9
            table[(*key,c)]=row
    return table


def transport(folder,counts):
    actual=defaultdict(dict)
    for r in read(folder/'CLIENTS.csv'):
        k=(*tag(r),int(r['stage']))
        ix=int(r['slot'])
        assert ix not in actual[k] and int(r['n'])>0
        actual[k][ix]=r
    groups=defaultdict(lambda:defaultdict(list))
    for r in read(folder/'FOLDS.csv'):
        key=(*tag(r),int(r['stage']))
        mode=r['mode']
        assert set(actual[key])==set(range(10))
        rows=list(actual[key].values())
        den=float(r['raw_ss'])
        res=float(r['residual_ss'])
        val=float(r['ratio'])
        assert den>0 and res>=0 and abs(res/den-val)<1e-10
        assert sum(int(x['n']) for x in rows)==int(r['n'])
        assert math.isclose(den,sum(float(x['raw_ss']) for x in rows),rel_tol=1e-10)
        if r['group']=='client':
            assert math.isclose(res,sum(float(x[mode+'_ss']) for x in rows),rel_tol=1e-10)
        groups[(*key,mode)][r['group']].append((int(r['draw']), val))
    result={}
    for r in read(folder/'DRIFT.csv'):
        key=(*tag(r),int(r['stage']))
        mode=r['mode']
        folds=groups[(*key,mode)]
        def pooled(name):
            assert sorted(i for i,_ in folds[name])==([0] if name=='client' else list(range(1,17)))
            return mean(x for _,x in folds[name])
        real,rand,cond=map(pooled,('client','random','within_class'))
        rows=list(actual[key].values())
        n=sum(int(x['n']) for x in rows)
        total=sum(float(x['raw_ss']) for x in rows)
        ss=sum(float(x[mode+'_ss']) for x in rows)
        old_ratio=float(r['ratio'])
        assert math.isclose(old_ratio,float(r['residual_ss'])/float(r['raw_ss']),rel_tol=1e-10)
        assert math.isclose(float(r['residual_rms'])**2*int(r['old_classes']),float(r['residual_ss']))
        assert math.isclose(float(r['drift_rms'])**2*int(r['old_classes']),float(r['raw_ss']))
        assert (*key,mode) not in result
        result[(*key,mode)]=dict(raw_rms=float(r['drift_rms']),residual_rms=float(r['residual_rms']),
             old_ratio=old_ratio,client_ratio=real,random_ratio=rand,conditional_ratio=cond,
             p=real-rand,q=real-cond,client_raw_rms=math.sqrt(total/n),client_residual_rms=math.sqrt(ss/n),
             macro_client_ratio=mean(float(x[mode+'_ss'])/float(x['raw_ss']) for x in rows))
    assert set(result)=={(*key,t,mode) for key in counts for t in range(2,11) for mode in MODES}
    return result


def fold_mean(single,counts):
    return {(*key,mode):{k:mean(single[(*key,t,mode)][k] for t in range(2,11)) for k in DRIFT}
            for key in counts for mode in MODES}


def compare(a,b):
    return {k:v-b[k] for k,v in a.items()}


def avg(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0]}


def dump(folder,name,table,labels):
    write(folder/(name+'.csv'),[dict(zip(labels,idx),**row) for idx,row in sorted(table.items())])


def grouped(table):
    pair=defaultdict(list)
    for (data,basis,seed,arm,mode),r in table.items():
        pair[data,basis,arm,mode].append(r)
    return {k:dict(seeds=len(v),**avg(v)) for k,v in pair.items()}


def deltas(table,cells):
    out={}
    for data,basis,seed,arm,c in table:
        assert c in cells
        if arm=='equal' and (data,basis,seed,'adamw',c) in table:
            out[data,basis,seed,c]=compare(table[data,basis,seed,arm,c],table[data,basis,seed,'adamw',c])
    return out


def interaction(pairs,metric,seeds):
    result=[]
    for s in seeds:
        row={'seed':s,'metric':metric}
        for basis in ('rrs','pca'):
            for c in CELLS:
                row[basis+'_'+c]=pairs['ir',basis,s,c][metric]
            row[basis+'_loss_gap']=row[basis+'_actual']-row[basis+'_joint']
        for c in CELLS:
            row['i_'+c]=row['rrs_'+c]-row['pca_'+c]
        row['H']=row['i_actual']-row['i_joint']
        row['H_center']=(row['i_actual']-row['i_center']+row['i_scatter']-row['i_joint'])/2
        row['H_scatter']=row['H']-row['H_center']
        assert abs(row['rrs_loss_gap']-row['pca_loss_gap']-row['H'])<1e-10
        result.append(row)
    return result


def matched(t):
    def get(a,c):
        return t['ir','rrs',2,a,c]
    low=get('half','actual')['new']
    high=get('three_quarters','actual')['new']
    tau=(get('equal','actual')['new']-low)/(high-low)
    assert 0<=tau<=1
    out=[]
    for cell in CELLS:
        eq=get('equal',cell)
        matched={k:lowval*(1-tau)+get('three_quarters',cell)[k]*tau for k,lowval in get('half',cell).items()}
        for arm,vals in [('equal',eq),('linear_reference',matched),('difference',compare(eq,matched))]:
            out.append(dict(seed=2,cell=cell,arm=arm,high_weight=tau,**vals))
    return out


def summarize(folder=BASE,preview=False):
    counts=check_counts(folder,preview)
    stats=classification(counts)
    single=transport(folder,counts)
    fit=fold_mean(single,counts)
    pairs=deltas(stats,CELLS)
    dp=deltas(fit,MODES)
    by=['dataset','basis','seed','arm']
    dump(folder,'READOUT',stats,by+['cell'])
    dump(folder,'ERROR_STAGE',single,by+['stage','mode'])
    dump(folder,'ERROR',fit,by+['mode'])
    dump(folder,'READOUT_MEAN',grouped(stats),['dataset','basis','arm','cell'])
    dump(folder,'ERROR_MEAN',grouped(fit),['dataset','basis','arm','mode'])
    if pairs:
        dump(folder,'PAIRED',pairs,['dataset','basis','seed','cell'])
        dump(folder,'ERROR_PAIRED',dp,['dataset','basis','seed','mode'])
    seeds=[s for s in range(3) if all(('ir',b,s,'actual') in pairs for b in ('rrs','pca'))]
    if seeds:
        write(folder/'INTERACTION.csv',[r for m in METRICS for r in interaction(pairs,m,seeds)])
    if ('ir','rrs',2,'three_quarters','actual') in stats:
        write(folder/'STEP_MATCH.csv',matched(stats))
    if len(seeds)==3:
        h=interaction(pairs,'aia2',seeds)
        ref=mean(r['i_actual'] for r in h)
        val=mean(r['H'] for r in h)
        decision=all(r['H']>0 for r in h) and val>=.5*ref
        rows=[dict(check='readout_interaction',metric='H_pp',value=val,limit=ref/2,
                   favorable_seeds=sum(r['H']>0 for r in h),passed=int(decision))]
        for metric in ['p','q']:
            vals=[fit['ir','rrs',s,'adamw','oat64'][metric] for s in seeds]
            dif=[dp['ir','rrs',s,'oat64'][metric] for s in seeds]
            errors=[dp['ir','rrs',s,'oat64']['client_ratio'] for s in seeds]
            votes=sum(a>0 and b<0 and e<0 for a,b,e in zip(vals,dif,errors))
            rows.append(dict(check='client_transfer',metric=metric+'_equal_minus_adamw',
                        value=mean(dif),limit=0,favorable_seeds=votes,passed=int(votes==3)))
        write(folder/'GATE.csv',rows)
    return stats,fit


if __name__=='__main__':
    summarize()
