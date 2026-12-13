"""Derive paired effects from the four public CSVs. Python >=3.10, stdlib only."""
import argparse
from itertools import product
from statistics import fmean

from audit import (HERE, POINTS, HEADS, GROUPS, BASE, LEARN, COUNT_COLS, EPS, Path,
                   check_end, validate, read, write, eq)
from rules import decision

SCOPES = {'all':POINTS, **{f'seed{s}':[p for p in POINTS if p[0]==s] for s in (0,1)},
          **{f'T{t}':[p for p in POINTS if p[1]==t] for t in (2,5,10)}}
METRICS = [g+'_'+k for g,k in product(GROUPS,('acc','within_pct','cross_pct','stolen_pct'))] + [
    'old_retention','old_kept_pct','old_recovered_pct','v_R','v_min_R','v_min_acc',
    'all_seen','balanced']
PAIRS = [g+'_'+k for g,k in product(GROUPS,('gained','lost','hits'))] + [
    'old_kept_diff','old_recovered_diff']
KEY = lambda p: dict(seed=p[0],stage=p[1])


def describe(pt,h,a,clients,geometry):
    tags = dict(**KEY(pt),head=h,arm=a,scale=clients[0]['scale'],selected=clients[0]['selected'],
                primary=clients[0]['primary'],projection=geometry['projection'],
                relative_norm=(geometry['projection']**2+geometry['orthogonal']**2)**.5)
    counts = {k:sum(r[k] for r in clients) for k in COUNT_COLS}
    stats = {}
    for g0 in GROUPS:
        g = g0+'_'
        n = counts[g+'n']
        for k,tag in (('hits','acc'),('within','within_pct'),('cross','cross_pct'),('stolen','stolen_pct')):
            stats[g+tag] = 100*counts[g+k]/n
        eq(stats[g+'acc'],stats[g+'within_pct']-stats[g+'stolen_pct'])
    worst = min(clients,key=lambda r:(r['v_R'],r['slot']))
    stats.update(old_retention=100*counts['old_kept']/(counts['old_kept']+counts['old_start_lost']),
                 old_kept_pct=100*counts['old_kept']/counts['old_n'],
                 old_recovered_pct=100*counts['old_start_gained']/counts['old_n'],
                 all_seen=100*(counts['old_hits']+counts['new_hits'])/(counts['old_n']+counts['new_n']),
                 balanced=(stats['old_acc']+stats['new_acc'])/2,
                 v_R=sum(r['weight']*r['v_R'] for r in clients),
                 v_min_R=worst['v_R'],v_min_R_slot=worst['slot'],v_min_R_n=worst['v_n'],
                 v_min_acc=min(100*r['v_hits']/r['v_n'] for r in clients))
    eq(stats['old_acc'],stats['old_kept_pct']+stats['old_recovered_pct'])
    learned = {k:sum(r[k] for r in clients) if h=='frozen' else None for k in LEARN}
    return dict(**tags,**stats,**learned,**counts)


def pair_counts(w,c):
    data = {}
    for g0 in GROUPS:
        g = g0+'_'
        # The cached W_lost column counts hits made by W but missed by c.
        data[g+'gained'] = c[g+'W_lost']
        data[g+'lost'] = c[g+'W_gained']
        data[g+'hits'] = w[g+'hits']-c[g+'hits']
        assert data[g+'hits']==data[g+'gained']-data[g+'lost']
        assert w[g+'n']==c[g+'n']
    return data


def contrast(w,c):
    d = {k:w[k]-c[k] for k in METRICS}
    for g in GROUPS:
        eq(d[g+'_acc'],d[g+'_within_pct']-d[g+'_stolen_pct'])
    # Old accuracy also includes examples missed by the shared start.
    kept = w['old_kept']-c['old_kept']
    recovered = w['old_start_gained']-c['old_start_gained']
    assert kept+recovered==w['old_hits']-c['old_hits']
    eq(d['old_acc'],d['old_kept_pct']+d['old_recovered_pct'])
    return dict(seed=w['seed'],stage=w['stage'],head=w['head'],against=c['arm'],scale=c['scale'],
                **d,**pair_counts(w,c),old_kept_diff=kept,old_recovered_diff=recovered)


def client_pair(w,c):
    fields = dict(seed=w['seed'],stage=w['stage'],head=w['head'],slot=w['slot'],selected=c['arm'],
                  scale=c['scale'],primary=w['primary'],weight=w['weight'],v_R=w['v_R']-c['v_R'])
    for g0 in GROUPS:
        g = g0+'_'
        n = w[g+'n']
        fields.update({g+'n':n,g+'W_hits':w[g+'hits'],g+'selected_hits':c[g+'hits'],
                       g+'acc':100*(w[g+'hits']-c[g+'hits'])/n})
        for k in ('within','cross','stolen','kept'):
            fields[g+k] = w[g+k]-c[g+k]
        assert w[g+'match_gained']==c[g+'W_lost'] and w[g+'match_lost']==c[g+'W_gained']
    fields['all_seen'] = 100*sum(w[k]-c[k] for k in ('old_hits','new_hits'))/(w['old_n']+w['new_n'])
    return dict(**fields,**pair_counts(w,c))


def matches(d,grid,hits):
    def location(split):
        target = hits['W'][split+'_hits']
        diffs = [hits[a][split+'_hits']-target for a in grid]
        if 0 in diffs:
            return 'exact'
        if min(diffs)<0<max(diffs):
            return 'bracket'
        return 'W_above' if max(diffs)<0 else 'W_below'
    return dict(**d,abs_v=abs(d['v_acc']),v_close=int(abs(d['v_acc'])<=.30+EPS),
                q_location=location('q'),v_location=location('v'),
                n_grid=len(grid),old_positive=int(d['old_acc']>EPS))


def intersections(pt,h,grid,rows):
    """Adjacent segments in scale order, never resorted by outcomes."""
    order = sorted(grid,key=grid.get)
    w = rows['W']
    for l,r in zip(order,order[1:]):
        left,right = rows[l],rows[r]
        v0,v1,y = (i['v_hits'] for i in (left,right,w))
        tag = dict(**KEY(pt),head=h,left=l,right=r,left_scale=grid[l],right_scale=grid[r],
                   v_n=w['v_n'],left_hits=v0,right_hits=v1,W_hits=y)
        if (v0-y)*(v1-y)>0:
            yield dict(**tag,kind='none')
            continue
        if v0==v1==y:
            cases = [('plateau_left',0.),('plateau_right',1.)]
        else:
            cases = [('exact' if y in (v0,v1) else 'between',(y-v0)/(v1-v0))]
        for kind,q in cases:
            assert 0<=q<=1
            eq((1-q)*v0+q*v1,y)
            def delta(m):
                return w[m]-((1-q)*left[m]+q*right[m])
            yield dict(**tag,kind=kind,right_weight=q,old_delta=delta('old_acc'),
                       new_delta=delta('new_acc'),all_delta=delta('all_seen'))


def summarize(scope,pts,h,name,rows):
    def get(p):
        block = rows[p,h]
        a = {'matched':block['W']['selected'],'primary_match':block['W']['primary']}.get(name,name)
        return block[a]
    observations = [get(p) for p in pts]
    differences = [contrast(rows[p,h]['W'],c) for p,c in zip(pts,observations,strict=True)]
    common = dict(scope=scope,head=h,arm=name,points=len(pts))
    means = {k:fmean(r[k] for r in observations) for k in METRICS}
    learn = {k:sum(r[k] for r in observations) if h=='frozen' else None for k in LEARN}
    deltas = {k:fmean(r[k] for r in differences) for k in METRICS}
    wins = {k+'_'+tag:sum(sign*r[k]>EPS for r in differences)
            for k in ('v_acc','old_acc','new_acc','all_seen','old_retention')
            for tag,sign in (('positive',1),('negative',-1))}
    counts = {k:sum(d[k] for d in differences) for k in PAIRS}
    return dict(**common,**means,**learn),dict(**common,**deltas,**wins,**counts)


def source(raw):
    names = ('CLIENTS','LOCK','CHECK','END')
    if raw is None:
        return {name:read(HERE/(name+'.csv')) for name in names}
    files = {}
    for name in names:
        suffixes = ('0','1') if name=='END' else [f'{s}_{t:02d}' for s,t in POINTS]
        files[name] = [r for key in suffixes for r in read(raw/f'{name.lower()}_{key}.csv')]
    return files


def analyze(files,prior=None):
    check_end(files['END'])
    for name in ('CLIENTS','LOCK','CHECK'):
        assert {(r['seed'],r['stage']) for r in files[name]}==set(POINTS)
    tables = {k:[] for k in ('BY_POINT','MATCH','PAIRS','CLIENT_PAIRS','INTERSECTIONS',
                             'SUMMARY','EFFECTS','GATE')}
    results = {}
    for pt in POINTS:
        subset = lambda key: [r for r in files[key] if (r['seed'],r['stage'])==pt]
        arms,grid,choices,index,meta = validate(pt,subset('CLIENTS'),subset('LOCK'),subset('CHECK'),prior)
        for h in HEADS:
            block = {a:describe(pt,h,a,[index[h,a,k] for k in range(10)],meta[a]) for a in arms}
            results[pt,h] = block
            tables['BY_POINT'].extend(block.values())
            w = block['W']
            tables['PAIRS'].extend(contrast(w,block[a]) for a in arms if a!='W')
            for mode,chosen in [('own',choices[h]),('primary',choices['rebuilt'])]:
                if mode=='primary' and h=='rebuilt':
                    continue
                d = matches(contrast(w,block[chosen]),grid,block)
                d.update(mode=mode,primary=choices['rebuilt'])
                tables['MATCH'].append(d)
            tables['CLIENT_PAIRS'].extend(client_pair(index[h,'W',k],index[h,choices[h],k])
                                          for k in range(10))
            tables['INTERSECTIONS'].extend(intersections(pt,h,grid,block))
    for (scope,pts),h in product(SCOPES.items(),HEADS):
        names = [*BASE,'matched']+(['primary_match'] if h=='frozen' else [])
        for name in names:
            avg,effect = summarize(scope,pts,h,name,results)
            tables['SUMMARY'].append(avg)
            tables['EFFECTS'].append(effect)
    retained = {a:sum(results[p,'frozen'][a]['learned_kept'] for p in POINTS)
                for a in ('W','flip','shuffle')}
    for h,mode in [('rebuilt','own'),('frozen','own'),('frozen','primary')]:
        selected = [r for r in tables['MATCH'] if r['head']==h and r['mode']==mode]
        overall = [results[p,h]['W']['all_seen']-results[p,h]['F1']['all_seen'] for p in POINTS]
        arrays = [[d[k] for d in selected] for k in ('v_acc','old_acc','new_acc')]
        gate = decision(*arrays,overall,retained)
        tables['GATE'].append(dict(head=h,mode=mode,primary_test=int(h=='rebuilt'),**gate))
    return tables


def main():
    assert __debug__, 'Run without -O so all validation checks are enabled'
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,help='Directory of private run shards when importing')
    parser.add_argument('--output',type=Path,default=HERE)
    parser.add_argument('--prior',type=Path,help='Optional previous CLIENTS.csv to verify frozen controls')
    args = parser.parse_args()
    files = source(args.raw)
    prior = None
    if args.prior is not None:
        prior = {(r['seed'],r['stage'],r['arm'],r['slot']):r for r in read(args.prior)}
        assert len(prior)==300
    tables = analyze(files,prior)
    args.output.mkdir(exist_ok=True,parents=True)
    if args.raw is not None:
        for k,v in files.items():
            write(args.output/(k+'.csv'),v)
    for k,v in tables.items():
        write(args.output/(k+'.csv'),v)
    print({k:len(v) for k,v in (files|tables).items()})
    for r in tables['GATE']:
        print(r)


if __name__=='__main__':
    main()
