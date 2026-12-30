"""Public aggregate-only checks and equal-weight paired analysis."""
from pathlib import Path
from statistics import mean
import csv
import json

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'records'
ARMS=['FF','FW','G150','G200','X1','D','D150','D200','DX','S','S150','S200','SX','NoOld','Common','Offset']


def load(path):
    return json.loads(path.read_text())


def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def measure(p):
    assert p['verified'] and p['test_loaded']==0
    assert set(p['old'])==set(p['new'])==set(ARMS)
    assert p['source']+1==p['task']
    ref=load(ROOT.parent/'retention_20261229'/'records'/f"point_{p['seed']}_{p['source']}.json")
    assert ref['sizes']==p['sizes']
    for k,v in p['fit'].items():
        assert v['n']==sum(p['sizes']['Q'])
        assert v['fitted_risk']<=v['free_risk']*1.0001+1e-8
    key=dict(seed=p['seed'],source=p['source'],task=p['task'])
    rows={}
    for a in ARMS:
        n,m=p['new'][a],p['old'][a]
        assert n['n']==sum(p['sizes']['V'])
        assert m['n']==ref['eval']['recent_dev']['FF']['n']
        assert m['start']==p['old']['FF']['start']
        assert m['lost']+m['kept']==m['start']
        assert m['kept']+m['recovered']==m['hits']
        assert 0<=m['lost_internal']<=m['lost']
        for g,s,j in (('new',n,'new_dev'),('old',m,'recent_dev')):
            assert 0<=s['hits']<=s['within']<=s['n']
            assert s['within']-s['hits']==s['stolen']<=s['cross']
            if a in ('FF','FW','G150','G200'):
                assert all(s[k]==v for k,v in ref['eval'][j][a].items())
            for base in ('FF','FW'):
                assert s['hits']-p[g][base]['hits']==s[base+'_won']-s[base+'_lost']
                if g=='old':
                    assert s['kept']-p[g][base]['kept']==s[base+'_kept_won']-s[base+'_kept_lost']
        if a not in ['FF','FW','G150','G200','X1']:
            assert m['within']==p['old']['FF']['within']
            assert m['lost_internal']==p['old']['FF']['lost_internal']
        if a.startswith('D'):
            tag={'D':'FW','D150':'G150','D200':'G200','DX':'X1'}[a]
            assert n['hits']==p['new'][tag]['hits']
            assert m['cross']==p['old'][tag]['cross']
        r=dict(**key,arm=a)
        for g,s in [('new',n),('old',m)]:
            r[g+'_acc']=100*s['hits']/s['n']
            r[g+'_within']=100*s['within']/s['n']
            for k in ('n','hits','stolen','cross','FF_won','FF_lost','FW_won','FW_lost'):
                r[g+'_'+k]=s[k]
        r['keep']=100*m['kept']/m['start']
        r['balanced']=(r['new_acc']+r['old_acc'])/2
        for k in ('start','kept','recovered','lost','lost_internal','FF_kept_won','FF_kept_lost'):
            r[k]=m[k]
        rows[a]=r
    return rows


def describe(values):
    assert len(values)==9
    return dict(mean=mean(values),wins=sum(v>1e-9 for v in values),
                ties=sum(abs(v)<=1e-9 for v in values),losses=sum(v< -1e-9 for v in values),
                seeds=[mean(values[s:s+3]) for s in [0,3,6]])


def main():
    assert load(DATA/'complete.json')['points']==9
    for s in range(3):
        end=load(DATA/f'end_{s}.json')
        assert end['test_loaded']==0 and end['seed']==s
        assert [v['stage'] for v in end['bases']]==list(range(2,11))
        assert max(end[k] for k in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'))<=1e-5
        assert max(max(v['max_abs_reference'],v['max_projector']) for v in end['bases'])<=1e-5
    points=[load(DATA/f'point_{s}_{t}.json') for s in range(3) for t in (3,6,8)]
    assert [(p['seed'],p['source']) for p in points]==[(s,t) for s in range(3) for t in (3,6,8)]
    checks=[measure(p) for p in points]
    metrics=('new_acc','old_acc','keep','balanced','new_within','old_within')
    write('POINTS.csv',[r for rows in checks for r in rows.values()])
    write('FIT.csv',[dict(seed=p['seed'],source=p['source'],teacher=k,**v,
                           dev_mse=p['dev_transfer']['mse'] if k=='FW' else '',
                           dev_zero=p['dev_transfer']['zero'] if k=='FW' else '')
                     for p in points for k,v in p['fit'].items()])
    def delta(a,b):
        return {k:describe([rows[a][k]-rows[b][k] for rows in checks]) for k in metrics}
    out=[]
    for a in ARMS:
        row=dict(arm=a)
        for k in checks[0][a]:
            if k in ('arm','seed','source','task'):
                continue
            vals=[r[a][k] for r in checks]
            row[k]=mean(vals) if k in metrics else sum(vals)
        for k,v in delta(a,'FF').items():
            row[k+'_vs_FF']=v['mean']
        out.append(row)
    write('ARMS.csv',out)
    pairs=[(k,'FF') for k in ARMS if k!='FF']+[('D','FW')]+[('S',k) for k in ('FW','D','NoOld','Offset','Common','S150','S200','SX')]
    comparisons={a+'-'+b:delta(a,b) for a,b in pairs}
    s=comparisons['S-FF']
    g=s['new_acc']
    cond={'new':g['mean']>=.40,'wins':g['wins']>=5,'seeds':sum(v>0 for v in g['seeds'])>=2,
          'old':s['old_acc']['mean']>=-.10,'keep':s['keep']['mean']>=-.10,
          'half':g['mean']>=max(0.,.5*comparisons['FW-FF']['new_acc']['mean'])}
    teach={a:(v['mean']>0 and v['wins']>=5) for a in ('SX','S150','S200')
           for v in [comparisons['S-'+a]['balanced']]}
    summary=dict(criteria=cond,advance=all(cond.values()),attribution=teach,teacher=all(teach.values()),
                 dual_keep_gain=comparisons['D-FW']['keep']['mean']>0,
                 comparisons=comparisons)
    (ROOT/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('conditions',cond,'teacher',teach)
    for r in out:
        print(r['arm'],*(round(r[k+'_vs_FF'],4) for k in metrics[:4]))


if __name__=='__main__':
    main()
