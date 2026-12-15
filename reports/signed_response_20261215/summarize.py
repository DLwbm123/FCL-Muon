"""Recompute all concordances from sealed forecasts and independently scored counts."""
import csv
import itertools
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
METHODS = ('H', 'C', 'G', 'T', 'D', 'P')
TARGETS = ('loss', 'seen_loss', 'gap_loss', 'mismatch', 'recent_loss',
           'earlier_loss', 'recent_mismatch', 'earlier_mismatch')
TYPES = ('all', 'across', 'within')


def read(name, path=HERE):
    with (path/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(name, rows, path=HERE):
    with (path/name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:(format(v, '.10f') if type(v) == float else v) for k,v in row.items()})


def key(r):
    return tuple(int(r[x]) for x in ('seed','stage','candidate'))


def gather(root, seeds):
    rows, audit = [], []
    for s in seeds:
        preds = read(f'predictions{s}.csv', root)
        obs = read(f'observed{s}.csv', root)
        checks = read(f'checks{s}.csv', root)
        tests = read(f'testchecks{s}.csv',root)
        assert len(preds)==len(obs)==108 and len(checks)==len(tests)==9
        for j,(a,b) in enumerate(zip(preds,obs)):
            assert key(a)==key(b)==(s, j//12+2, j%12) and int(a['pair'])==int(b['pair'])==(j%12)//2
            rows.append({**a,**b})
        for j,(a,b) in enumerate(zip(checks,tests)):
            assert (s,j+2)==(int(a['seed']),int(a['stage']))==(int(b['seed']),int(b['stage']))
            assert int(a['test_before_lock'])==0 and int(b['lock_before_test'])==1
            assert float(a['final_qkv_max_abs'])==0. and float(a['final_history_rel'])<1.e-5
            assert int(a['rank'])==32 and float(a['step'])>0
            assert max(float(a[k]) for k in ['birth_check','transport_check'])<1.e-4
            assert max(float(a['train_feature_max_abs']),float(b['test_feature_max_abs']))<1.e-5
            audit.append({**a,**b})
    return rows,audit


def verify(row):
    a = {k:int(v) for k,v in row.items() if k in (
        'loss','lost','gained','hits','base_hits','seen','base_seen','seen_loss',
        'chosen_neighbor','same_cohort','n','earlier_n','recent_n','recent_loss','earlier_loss')}
    assert a['loss']==a['lost']-a['gained']==a['base_hits']-a['hits']
    assert a['seen_loss']==a['base_seen']-a['seen']
    assert a['seen']<=a['hits']<=a['n'] and a['base_seen']<=a['base_hits']<=a['n']
    assert 0<=a['chosen_neighbor']<=a['same_cohort']<=a['lost']
    assert a['recent_n']+a['earlier_n']==a['n'] and a['recent_loss']+a['earlier_loss']==a['loss']
    assert all(math.isfinite(float(row[k])) and float(row[k])>=0 for k in METHODS)
    assert all(math.isfinite(float(row[k])) for k in TARGETS if row[k]!='')


def per_point(rows, target, sub):
    """Excluding truth ties; predicted ties give exactly half a point."""
    seed, t, _ = key(rows[0])
    pairs, usable = 0, 0
    correct = dict.fromkeys(METHODS,0)
    ties = dict.fromkeys(METHODS,0)
    for a,b in itertools.combinations(rows,2):
        if sub=='within' and a['pair']!=b['pair']:
            continue
        if sub=='across' and a['pair']==b['pair']:
            continue
        pairs += 1
        diff = float(a[target])-float(b[target])
        if diff==0:
            continue
        usable += 1
        for k in METHODS:
            m = float(a[k])-float(b[k])
            ties[k] += int(m==0)
            correct[k] += (1 if m==0 else 2*int(diff*m>0))
    assert pairs=={'all':66,'across':60,'within':6}[sub]
    out = dict(seed=seed, stage=t, target=target, pairs=sub, possible=pairs, usable=usable,
               truth_ties=pairs-usable)
    out.update({k:(50.*correct[k]/usable if usable else '') for k in METHODS})
    out.update({'D_minus_'+k:(out['D']-out[k] if usable else '') for k in METHODS if k!='D'})
    out.update({'ties_'+k:ties[k] for k in METHODS})
    return out


def macro(sub, **group):
    eligible = [row for row in sub if row['usable']>0]
    ans = dict(**group, points=len(sub), evaluable=len(eligible),
               possible=sum(z['possible'] for z in sub),usable=sum(z['usable'] for z in sub))
    for k in METHODS:
        # Seed first; a non-evaluable stage is explicitly excluded and counted.
        byseed = [mean(r[k] for r in eligible if r['seed']==s)
                  for s in sorted(set(r['seed'] for r in eligible))]
        ans[k] = mean(byseed) if byseed else ''
    for k in METHODS:
        if k!='D':
            ans['D_minus_'+k]=ans['D']-ans[k] if eligible else ''
    return ans


def summarize(rows,seeds):
    stages,seedrows,bytime,overall,coverage = [],[],[],[],[]
    for ix,row in enumerate(rows):
        verify(row)
        assert key(row)==(seeds[ix//108],(ix%108)//12+2,ix%12)
    for s,t in itertools.product(seeds,range(2,11)):
        z=[r for r in rows if key(r)[:2]==(s,t)]
        assert len(z)==12 and all(len({r[k] for r in z})==1 for k in ['n','base_hits','base_seen'])
        for j in range(0,12,2):
            assert all(z[j][k]==z[j+1][k] for k in ('H','C'))
        for target,sub in itertools.product(TARGETS,TYPES):
            if t==2 and target.startswith('earlier'):
                continue
            stages.append(per_point(z,target,sub))
        n=int(z[0]['n'])
        stat={k:sum(int(x[k]) for x in z) for k in ['lost','gained','loss','same_cohort','chosen_neighbor']}
        losses=[int(x['loss']) for x in z]
        coverage.append(dict(seed=s,stage=t,n=n,baseline=int(z[0]['base_hits']),
                        **stat,low=min(losses),high=max(losses),distinct=len(set(losses)),
                        range_pp=100*(max(losses)-min(losses))/n))
    for target,sub in itertools.product(TARGETS,TYPES):
        z=[r for r in stages if (r['target'],r['pairs'])==(target,sub)]
        for s in seeds:
            seedrows.append(macro([r for r in z if r['seed']==s],target=target,pairs=sub,seed=s))
        for t in sorted(set(r['stage'] for r in z)):
            bytime.append(macro([r for r in z if r['stage']==t],target=target,pairs=sub,stage=t))
        for i,j in [(2,10),(2,4),(5,7),(8,10)]:
            overall.append(macro([r for r in z if i<=r['stage']<=j],target=target,pairs=sub,
                                 window=f'T{i}-T{j}'))
    return stages,seedrows,bytime,overall,coverage


def primary(rows):
    return [r for r in rows if r['target']=='loss' and r['pairs']=='all']


def gates(byseed,summary,coverage):
    full=primary(summary)[0]
    late=primary(summary)[-1]
    others=[k for k in METHODS if k!='D']
    best=max(others,key=lambda k:full[k])
    lead=full['D']-full[best]
    consecutive=sum(r['D']!='' and r['D']>max(r['H'],r['G']) for r in primary(byseed))
    losses=sum(r['lost'] for r in coverage)
    fraction=100*sum(r['chosen_neighbor'] for r in coverage)/max(losses,1)
    late_gap=late['D']-max(late['H'],late['G']) if late['D']!='' else -100.
    rules=[('evaluable',full['evaluable'],'=27',full['evaluable']==27),
           ('D_percent',full['D'],'>=65',full['D']>=65),
           ('D_minus_best_'+best,lead,'>=5',lead>=5),
           ('late_D_minus_max_H_G',late_gap,'>0',late_gap>0),
           ('seeds_D_above_H_G',consecutive,'>=2',consecutive>=2),
           ('directed_neighbor_coverage_percent',fraction,'>=25',fraction>=25)]
    return [dict(test=n,value=v,threshold=crit,passed=int(ok)) for n,v,crit,ok in rules]


def main():
    import sys
    seeds=[0,1,2]
    if len(sys.argv)>1:
        rows,audit=gather(Path(sys.argv[1]),seeds)
        write('CANDIDATES.csv',rows)
        write('CHECKS.csv',audit)
    else:
        rows=read('CANDIDATES.csv')
        audit=read('CHECKS.csv')
    assert len(rows)==324 and len(audit)==27
    a,b,c,d,e=summarize(rows,seeds)
    files=[('PER_STAGE.csv',a),('BY_SEED.csv',b),('BY_STAGE.csv',c),('SUMMARY.csv',d),
           ('COVERAGE.csv',e),('GATE.csv',gates(b,d,e))]
    for name,table in files:
        write(name,table)
    for row in primary(d):
        print(row['window'], row['usable'], *(f'{k} {row[k]:.3f}' for k in METHODS))
    print(files[-1][1])


if __name__=='__main__':
    main()
