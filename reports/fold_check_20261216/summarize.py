"""Reproduce the decision tables using only the five aggregate CSVs."""
from pathlib import Path
import csv
from statistics import mean
import math

ROOT=Path(__file__).resolve().parent

def read(name):
    with (ROOT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def write(name,rows):
    with (ROOT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def summary():
    rows=read('PER_STAGE')
    diag=read('DIRECTIONS')
    params=read('SETTINGS')
    audit=read('CHECKS')
    swaps=read('SWAPS')
    assert len(rows)==len(params)==len(swaps)==117 and len(diag)==36
    assert len(audit)==10 and sum(int(r['loaded']) for r in audit)==24000
    for i,r in enumerate(audit,1):
        assert int(r['stage'])==i and int(r['test_access'])==0
        assert int(r['loaded'])==int(r['fit'])+int(r['held'])
        assert int(r['fit'])==int(r['fold0'])+int(r['fold1'])
        assert int(r['whole_classes'])+int(r['fallback_classes'])==20
        assert max(float(r[x]) for x in ['direct_error_max_abs','paired_fold_max_abs'])<1e-7
    s={(int(r['stage']),r['arm']):r for r in rows}
    ts=range(2,11)
    for (t,k),r in s.items():
        assert int(r['n'])==sum(int(v['held']) for v in audit[:t])
        assert int(r['new_n'])==int(audit[t-1]['held'])
        assert int(r['hits'])==int(r['old_hits'])+int(r['new_hits'])
        assert abs(100*int(r['hits'])/int(r['n'])-float(r['acc']))<1e-9
    for r in swaps:
        i=int(r['stage'])
        assert (int(s[i,r['arm']]['hits'])-int(s[i,r['ref']]['hits'])==
                int(r['gained'])-int(r['lost']))
    def avg(group,key):
        return mean(float(x[key]) for x in group)
    def pct(group,key,n):
        return mean(100*int(x[key])/int(x[n]) for x in group)
    result={}
    for k in ('L','A','B','C','C32','D','Dmatch','E','F1','F2','F3','G','H'):
        g=[s[t,k] for t in ts]
        h=g[1:]
        end=g[-1]
        result[k]=dict(arm=k,aia=avg(g,'acc'),old=avg(h,'old'),new=avg(h,'new'),
            old_in=pct(h,'old_in','old_n'),new_in=pct(h,'new_in','new_n'),
            old_to_new=pct(h,'old_to_new','old_n'),new_to_old=pct(h,'new_to_old','new_n'),
            last=float(end['acc']),last_old=float(end['old']),last_new=float(end['new']),
            t10_old_hits=int(end['old_hits']),t10_new_hits=int(end['new_hits']))
    for r in result.values():
        r['G_minus_arm']=result['G']['aia']-r['aia']
    write('SUMMARY',list(result.values()))
    base=max(('B','C','D','E'),key=lambda k:result[k]['aia'])
    fbest=max(('F1','F2','F3'),key=lambda k:result[k]['aia'])
    diag_g=[r for r in diag if r['arm']=='G']
    assert [int(r['stage']) for r in diag_g]==list(ts)
    both=sum(float(r['rank1'])>1e-10 for r in diag_g)
    joint=avg([r for r in swaps if r['arm']=='B' and r['ref']=='A'],'either_pp')
    def delta(key,ref=base):
        return result['G'][key]-result[ref][key]
    gate=[]
    def rule(test,value,cut,comp,ref,main):
        passed=value>cut if comp=='>' else value>=cut
        gate.append(dict(test=test,ref=ref,value=value,sign=comp,threshold=cut,passed=int(passed),main=main))
    rule('either_A_B_minus_A',joint,.50,'>=','A',1)
    rule('positive_stages',both,5,'>=','rank1',1)
    rule('aia',delta('aia'),.30,'>=',base,1)
    for k in ('old','new'):
        rule(k,delta(k),-.10,'>=',base,1)
    rule('owner_vs_shuffle',delta('aia',fbest),0.,'>',fbest,0)
    rule('cross_term',delta('aia','H'),0.,'>','H',0)
    write('GATE',gate)
    detail=[]
    for t,q in zip(ts,diag_g):
        a=s[t,'A']
        b=s[t,'B']
        g=s[t,'G']
        h=s[t,base]
        row=dict(stage=t,n=int(g['n']),A=float(a['acc']),B=float(b['acc']),
                 D=float(s[t,'D']['acc']),E=float(s[t,'E']['acc']),G=float(g['acc']),
                 best=base,G_minus_best=float(g['acc'])-float(h['acc']),G_minus_A=float(g['acc'])-float(a['acc']),
                 old_hits_change=int(g['old_hits'])-int(h['old_hits']) if t>2 else '',
                 new_hits_change=int(g['new_hits'])-int(h['new_hits']),
                 rank=int(q['rank']),rank1=float(q['rank1']))
        for side in ['old','new']:
            valid=side=='new' or t>2
            row[side+'_predicted']=float(q['gain_'+side])
            row[side+'_audit_gain']=float(a[side+'_loss'])-float(g[side+'_loss']) if valid else ''
            row[side+'_acc_delta']=float(g[side])-float(a[side]) if valid else ''
        detail.append(row)
    write('STAGES',detail)
    for r in result.values():
        print(r['arm'],*(round(r[k],4) for k in ('aia','old','new','last','last_old','last_new')))
    print('all declared main conditions passed',all(g['passed'] for g in gate if g['main']))
    print('best control',base,'best shuffled',fbest)
    for r in gate:print(r['test'],round(r['value'],6),r['passed'])

if __name__=='__main__':
    summary()
