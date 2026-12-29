"""Count-only verification and matched-gain tables for the one-stage extension."""
from pathlib import Path
import json
import csv
from statistics import mean

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'records'
POINTS=[(s,t) for s in range(3) for t in (3,6,8)]
MATCH=['FF','G125','G150','G200','Norm']
OLD=['recent_dev','old_test','earlier_test','recent_test']
NEW=['new_dev','new_test']
SCALE={'Zero':0.,'Half':.5,'FF':1.,'G125':1.25,'G150':1.5,'G200':2.}


def load(f):
    return json.loads(f.read_text())


def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def metrics(p,k):
    e=p['eval']
    row={}
    for group in OLD+NEW:
        a=e[group][k]
        row[group]=100*a['hits']/a['n']
        row[group+'_within']=100*a['within']/a['n']
        row[group+'_cross']=100*a['cross']/a['n']
        if group in OLD:
            row[group+'_kept']=100*a['kept']/a['start']
            row[group+'_lost']=100*a['lost']/a['n']
            row[group+'_recovered']=100*a['recovered']/a['n']
    a=p['all_seen'][k]
    row['seen']=100*a['hits']/a['n']
    return row


def check(p):
    assert p['verified'] and p['from_task']+1==p['task']
    assert (p['seed'],p['from_task']) in POINTS
    ref=load(ROOT.parent/'accumulation_20261229'/'records'/f"point_{p['seed']}_{p['from_task']}.json")
    assert p['visits']==sum(p['sizes']['P'])*25
    assert all(len(z)==10 for z in p['sizes'].values())
    assert max(p['cumulative_error'],p['geometry_error'])<=1e-5
    lock=p['lock']
    assert lock['n']==sum(p['sizes']['Q'])
    assert all(lock['scales'][k]==v for k,v in SCALE.items())
    cal=min(MATCH,key=lambda a:(abs(lock['hits'][a]-lock['hits']['FW']),lock['scales'][a]))
    assert lock['chosen']==cal and lock['beta']==lock['scales'][cal]
    keys=set(lock['scales'])|{'FW'}
    assert set(lock['hits'])==keys and set(p['all_seen'])==keys
    e=p['eval']
    assert e['recent_dev']['FF']['n']==sum(ref['sizes']['V'])
    assert e['recent_dev']['FF']['start']==ref['flows']['V']['FF']['HH']
    assert e['new_dev']['FF']['n']==sum(p['sizes']['V'])
    assert p['follow']['n']==sum(ref['flows']['V']['FW'][k] for k in ('JH','IH'))
    assert p['test_loaded']==e['old_test']['FF']['n']+len(keys)*p['all_seen']['FF']['n']
    for group in OLD+NEW:
        z=e[group]
        assert set(z)==keys
        assert len({a['n'] for a in z.values()})==1
        for k,a in z.items():
            assert 0<=a['hits']<=a['within']<=a['n']
            assert a['within']-a['hits']==a['stolen']<=a['cross']
            if group in OLD:
                assert a['start']==z['FF']['start']>0
                assert a['kept']+a['lost']==a['start']
                assert a['hits']==a['kept']+a['recovered']
        for k in ('FF','Norm',cal):
            pair=p['pairs'][group][k]
            assert pair['won']-pair['lost']==z['FW']['hits']-z[k]['hits']
            if group in OLD:
                assert pair['kept_won']-pair['kept_lost']==z['FW']['kept']-z[k]['kept']
    for a in keys:
        for k,v in e['old_test'][a].items():
            assert v==e['recent_test'][a][k]+e['earlier_test'][a][k]
        for k in ['n','hits']:
            assert p['all_seen'][a][k]==e['old_test'][a][k]+e['new_test'][a][k]


def difference(x,y):
    return {k:x[k]-y[k] for k in x}


def reduce_point(p):
    check(p)
    l=p['lock']
    cal=l['chosen']
    s=l['scales']
    key=dict(seed=p['seed'],source=p['from_task'],task=p['task'])
    e=p['eval']
    att={a:metrics(p,a) for a in [*s,'FW']}
    diff=difference(att['FW'],att[cal])
    arms=[dict(**key,arm=a,beta=s.get(a,''),selected=int(a==cal),q=l['hits'][a],**v)
          for a,v in att.items()]
    row=dict(**key,cal=cal,beta=l['beta'],q_gap=l['hits']['FW']-l['hits'][cal],
             abs_dev=abs(diff['new_dev']),FW_gain=att['FW']['new_dev']-att['FF']['new_dev'],
             Cal_gain=att[cal]['new_dev']-att['FF']['new_dev'],**diff)
    for g in ['recent_dev','old_test']:
        fw,ctrl=e[g]['FW'],e[g][cal]
        row[g+'_initial']=fw['start']
        row[g+'_kept_diff']=fw['kept']-ctrl['kept']
        row[g+'_fixed_diff']=fw['recovered']-ctrl['recovered']
        row[g+'_hits_diff']=fw['hits']-ctrl['hits']
    # Fixed descriptive polyline, with no extrapolation or deployment.
    target=e['new_dev']['FW']['hits']
    order=sorted(s,key=s.get)
    hits={a:e['new_dev'][a]['hits'] for a in order}
    cross=[]
    def add(a,b,weight):
        interp={k:(1-weight)*v+weight*att[b][k] for k,v in att[a].items()}
        d=difference(att['FW'],interp)
        assert abs(d['new_dev'])<1e-8
        cross.append(dict(**key,left=a,right=b,right_weight=weight,**d))
    for a in order:
        if hits[a]==target:
            add(a,a,0.)
    for a,b in zip(order,order[1:]):
        if (hits[a]-target)*(hits[b]-target)<0:
            add(a,b,(target-hits[a])/(hits[b]-hits[a]))
    row['crossings']=len(cross)
    for group in ['recent_dev','old_test']:
        k=group+'_kept'
        best=min(cross,key=lambda r:r[k]) if cross else None
        for m in [k,group,'new_test','seen']:
            row['curve_'+group+'_'+m]=best[m] if best else ''
    return row,arms,cross


def describe(rows,k):
    vals=[a[k] for a in rows]
    return dict(mean=mean(vals),wins=sum(v>1e-9 for v in vals),ties=sum(abs(v)<=1e-9 for v in vals),
                losses=sum(v< -1e-9 for v in vals),
                seeds=[mean(a[k] for a in rows if a['seed']==i) if any(a['seed']==i for a in rows)
                       else None for i in range(3)])


def summarize(points):
    rows,arms,curves=[],[],[]
    for p in points:
        a,b,c=reduce_point(p)
        rows.append(a)
        arms.extend(b)
        curves.extend(c)
    write('PAIRED.csv',rows)
    write('ARMS.csv',arms)
    if curves:
        write('CROSSINGS.csv',curves)
    out={k:describe(rows,k) for k in ['FW_gain','Cal_gain','new_dev','abs_dev','new_test','seen',
                                     'recent_dev_kept','recent_dev','old_test_kept','old_test',
                                     'earlier_test_kept','recent_test_kept','old_test_within','old_test_cross']}
    out['within_030']=sum(x['abs_dev']<=.30+1e-9 for x in rows)
    out['matched']=out['abs_dev']['mean']<=.15+1e-9 and out['within_030']>=8
    covered=[a for a in rows if a['crossings']]
    out['coverage']=len(covered)
    for group in ['recent_dev','old_test']:
        val=out[group+'_kept']
        gate=(val['mean']>=.20 and val['wins']>=6 and sum(a>0 for a in val['seeds'])>=2
              and out[group]['mean']>=0)
        if group=='old_test':
            gate=gate and out['new_test']['mean']>=-.20
        out[group+'_passes']=out['matched'] and gate
        if covered:
            out[group+'_curve']={k:describe(covered,'curve_'+group+'_'+k)
                                 for k in [group+'_kept',group,'new_test','seen']}
    combined=[]
    for key in ('FF','FW','Cal','Norm'):
        def choice(p):
            return p['lock']['chosen'] if key=='Cal' else key
        vals=[metrics(p,choice(p)) for p in points]
        for group in OLD+NEW:
            data=[p['eval'][group][choice(p)] for p in points]
            info={k:sum(r.get(k,0) for r in data) if k in data[0] else ''
                  for k in ['n','hits','within','cross','stolen','start','kept','lost',
                            'recovered','lost_cross','lost_internal']}
            combined.append(dict(arm=key,group=group,**info,
                                 accuracy=mean(x[group] for x in vals),
                                 retention=mean(x[group+'_kept'] for x in vals) if group in OLD else '',
                                 within_pp=mean(x[group+'_within'] for x in vals),
                                 cross_pp=mean(x[group+'_cross'] for x in vals)))
    write('COUNTS.csv',combined)
    out['prior_gains']={a:sum(x['follow'][a] for x in points) for a in ['n','FF','FW','Norm']}
    out['prior_gains']['Cal']=sum(x['follow'][x['lock']['chosen']] for x in points)
    return out


def main():
    assert load(DATA/'complete.json')['points']==len(POINTS)
    for i in range(3):
        a=load(DATA/f'end_{i}.json')
        assert a['seed']==i and [r['stage'] for r in a['bases']]==list(range(2,11))
        assert max(a[k] for k in ['qkv_max_abs','history_rel','center_max_abs','scatter_rel'])<=1e-5
        assert all(max(z['max_abs_reference'],z['max_projector'])<=1e-5 for z in a['bases'])
    points=[load(DATA/f'point_{s}_{t}.json') for s,t in POINTS]
    assert [(p['seed'],p['from_task']) for p in points]==POINTS
    out=summarize(points)
    (ROOT/'SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('V absolute gap',out['abs_dev']['mean'],'covered',out['within_030'],'matched',out['matched'])
    for k in ['new_dev','recent_dev_kept','old_test_kept','old_test','new_test','seen']:
        print(k,out[k])
    print('curve coverage',out['coverage'])


if __name__=='__main__':
    main()
