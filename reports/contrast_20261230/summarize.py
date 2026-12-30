"""Check matched-gate invariants, transfer error and old/new accuracy."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'records'
NATIVE=('FF','FW','G150','G200','X1')
ORDER=[*NATIVE,*(a+'_cell' for a in NATIVE),'FW_identity','FW_shift','FW_raw','FW_client',
       'FW_newmean','FW_shuffled','FW_parallel','FW_prior']
RATES=('keep','old','new','balanced','within','retained_by_gate','rank_loss','error','flip')
COUNTS=('initial','kept','lost','recovered','new_n','new_hits','old_n','old_hits',
        'lost_rank','lost_cross','won','ceded','won_kept','lost_kept')


def load(f):
    return json.loads(f.read_text())


def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def inspect(p,split):
    assert p['test_loaded']==0 and p['verified']
    ref=load(ROOT.parent/'retention_20261229'/'records'/f"point_{p['seed']}_{p['source']}.json")
    assert p['sizes']==ref['sizes']
    assert p['source']+1==p['task']
    for m in p['fit'].values():
        assert m['presamples']==sum(p['sizes']['P'])
        assert m['width']==p['source']*20 and m['clients']==10
        assert m['normal_error']<=1e-4 and m['residual_df']>0
    old,new=(p['groups'][g+split] for g in ['old','new'])
    assert set(old)==set(new)==set(ORDER)
    out={}
    for arm in ORDER:
        o,n=old[arm],new[arm]
        base=arm.split('_')[0]
        refold=old[base]
        assert 0<o['start']==old['FF']['start']<=o['n']
        assert o['n']==old['FF']['n'] and n['n']==sum(p['sizes'][split])
        assert o['kept']+o['recovered']==o['hits']<=o['within']<=o['n']
        assert o['kept']+o['lost']==o['start']
        assert o['lost_cross']+o['lost_rank']==o['lost']
        assert o['hits']-refold['hits']==o['won']-o['ceded']
        assert o['kept']-refold['kept']==o['won_kept']-o['lost_kept']
        assert o['lost_cross']==refold['lost_cross'] and o['cross']==refold['cross']
        assert n['hits']==new[base]['hits'] and n['within']==new[base]['within']
        assert n['won']==n['ceded']==0
        if arm=='FW_prior':
            assert o['recovered']==o['lost_rank']==0
        if split=='V' and arm in ('FF','FW','G150','G200'):
            for z,k in [(o,'recent_dev'),(n,'new_dev')]:
                assert all(z[field]==v for field,v in ref['eval'][k][arm].items())
        u=100*o['hits']/o['n']
        v=100*n['hits']/n['n']
        row=dict(seed=p['seed'],source=p['source'],task=p['task'],split=split,arm=arm,
                 keep=100*o['kept']/o['start'],old=u,new=v,balanced=.5*(u+v),
                 within=100*o['within']/o['n'],retained_by_gate=100*(1-o['lost_cross']/o['start']),
                 rank_loss=100*o['lost_rank']/o['start'],error=o['err'],flip=100*o['swapped']/o['n'],
                 initial=o['start'],new_n=n['n'],new_hits=n['hits'],old_n=o['n'],old_hits=o['hits'])
        for k in COUNTS:
            if k not in row:
                row[k]=o[k]
        out[arm]=row
    return out


def describe(rows,a,b,k):
    vals=[r[a][k]-r[b][k] for r in rows]
    return dict(mean=mean(vals),wins=sum(z>1e-9 for z in vals),ties=sum(abs(z)<=1e-9 for z in vals),
                losses=sum(z< -1e-9 for z in vals),seeds=[mean(vals[i:i+3]) for i in [0,3,6]])


def aggregate(points):
    summaries=[]
    per_point=[]
    deltas={}
    for split in ['V','Q']:
        rows=[inspect(p,split) for p in points]
        per_point.extend(r[k] for r in rows for k in ORDER)
        for k in ORDER:
            z=dict(split=split,arm=k)
            z.update({name:mean(r[k][name] for r in rows) for name in RATES})
            z.update({name:sum(r[k][name] for r in rows) for name in COUNTS})
            summaries.append(z)
        deltas[split]={k:{m:describe(rows,'FW_cell',k,m) for m in RATES} for k in ORDER if k!='FW_cell'}
    write('POINTS.csv',per_point)
    write('ARMS.csv',summaries)
    write('FIT.csv',[dict(seed=p['seed'],source=p['source'],arm=k,**v)
                     for p in points for k,v in p['fit'].items()])
    fw=deltas['V']['FW']
    ff=deltas['V']['FF']
    aux=deltas['Q']['FW']
    k=fw['keep']
    conditions=dict(keep=k['mean']>=.20,wins=k['wins']>=6,seeds=sum(v>0 for v in k['seeds'])>=2,
                    net=fw['old']['mean']>=0,aux_keep=aux['keep']['mean']>0,aux_net=aux['old']['mean']>=-.10)
    practical=dict(new=ff['new']['mean']>=.40,old=ff['old']['mean']>=-.10)
    mechanism={}
    for mode in ('identity','shift','raw','shuffled'):
        z=deltas['V']['FW_'+mode]
        x,y=z['keep']['mean'],z['old']['mean']
        mechanism[mode]=min(x,y)>=-1e-9 and max(x,y)>1e-9
    return dict(conditions=conditions,practical=practical,mechanism=mechanism,
                keep_pass=all(conditions.values()),practical_pass=all(practical.values()),
                mechanism_pass=all(mechanism.values()),paired=deltas)


def main():
    assert load(DATA/'complete.json')['points']==9
    for i in range(3):
        v=load(DATA/f'end_{i}.json')
        assert v['seed']==i and v['test_loaded']==0
        assert [x['stage'] for x in v['bases']]==list(range(2,11))
        assert max(max(x['max_abs_reference'],x['max_projector']) for x in v['bases'])<=1e-5
        assert max(v[k] for k in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'))<=1e-5
    points=[load(DATA/f'point_{s}_{t}.json') for s in range(3) for t in (3,6,8)]
    assert [(p['seed'],p['source']) for p in points]==[(s,t) for s in range(3) for t in (3,6,8)]
    info=aggregate(points)
    (ROOT/'SUMMARY.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    for k in ['conditions','practical','mechanism']:
        print(k,info[k])
    for split in ['V','Q']:
        for a in ['FW','FF','FW_identity','FW_raw','FW_shuffled','FW_parallel']:
            print(split,'cell vs',a,*(round(info['paired'][split][a][k]['mean'],4) for k in ('keep','old','new','balanced')))


if __name__=='__main__':
    main()
