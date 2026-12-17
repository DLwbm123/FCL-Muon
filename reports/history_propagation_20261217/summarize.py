"""Reproduce all summaries from the released counts and geometric diagnostics."""
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean
import sys
from references import PLAN, CELLS, ARMS, KEY, COUNTS, read, save, ident, build

BASE = Path(__file__).resolve().parent
WINDOWS = {'T2-10':range(2,11),'T2-4':range(2,5),'T5-9':range(5,10),'T10':[10],'T1-10':range(1,11)}
STAGES = range(2,11)
METRICS = ('all','old','new','old_within','new_within','old_to_new','new_to_old',
           'old_lost_to_new','new_lost_to_old','old_contribution','new_contribution',
           'old_margin','new_margin')
FIELDS = ('delta_R','delta_S','delta_J','H','L','reset_adamw','reset_equal','fresh_adamw','fresh_equal')
GEOM = ('previous','propagated','innovation','cross','total','amplification')
ADJ = ('adj_old_gain','adj_old_loss','adj_new_gain','adj_new_loss')
TRIPLES = sorted({p[:3] for p in PLAN})


def near(x,y):
    assert isclose(x,y,rel_tol=1e-8,abs_tol=1e-10), (x,y)


def numeric(x):
    f=float(x)
    assert isfinite(f)
    return f


def collect(root):
    """Import only completed rows. After release this step is not needed."""
    for stem,name,n in [('verified','CHECKS',1),('points','PER_STAGE',30),('diag','GEOMETRY',9)]:
        allrows=[]
        for i,spec in enumerate(PLAN):
            rows=read(root/f'{stem}_{i}.csv')
            assert len(rows)==n
            for r in rows:
                assert (r['condition'],r['basis'],int(r['seed']),r['arm'])==spec
            allrows.extend(rows)
        save(BASE/(name+'.csv'),allrows)


def data():
    book=build()
    checked=set()
    points={}
    for r in read(BASE/'PER_STAGE.csv'):
        k=ident(r)
        assert k not in points
        for f in (*COUNTS,*ADJ):
            r[f]=int(r[f])
            assert r[f]>=0
        if k in book:
            assert all(r[f]==book[k][f] for f in COUNTS if book[k][f]!=''),k
            checked.add(k)
        assert r['samples']==r['old_n']+r['new_n'] and r['hits']==r['old_hits']+r['new_hits']
        assert (k[-2]==1)==(r['old_n']==0)
        for group in ('old','new'):
            assert r[group+'_hits']<=r[group+'_within_hits']<=r[group+'_n']
            cross=r[group+('_to_new' if group=='old' else '_to_old')]
            assert r[group+'_within_hits']-r[group+'_hits']<=cross<=r[group+'_n']-r[group+'_hits']
        scores={'all':100*r['hits']/r['samples']}
        if r['old_n']:
            for g,other in [('old','new'),('new','old')]:
                n=r[g+'_n']
                scores[g]=100*r[g+'_hits']/n
                scores[g+'_within']=100*r[g+'_within_hits']/n
                scores[g+'_to_'+other]=100*r[g+'_to_'+other]/n
                scores[g+'_lost_to_'+other]=scores[g+'_within']-scores[g]
                scores[g+'_contribution']=100*r[g+'_hits']/r['samples']
                scores[g+'_margin']=numeric(r[g+'_margin'])
            near(scores['old_contribution']+scores['new_contribution'],scores['all'])
        points[k]=dict(r,**scores)
    assert checked==set(book)
    assert set(points)=={p+(t,c)for p in PLAN for t in range(1,11)for c in CELLS}
    geom={}
    for r in read(BASE/'GEOMETRY.csv'):
        k=(r['condition'],r['basis'],int(r['seed']),r['arm'],int(r['stage']))
        assert k not in geom
        for f in list(r):
            if f not in KEY and r[f]!='':
                r[f]=numeric(r[f])
        assert r['clients']==(8 if k[0]=='partial' else 10) and r['old_classes']==20*(k[-1]-1)
        for var in ['mu','scatter']:
            prev,carry,innov,cross,total,gain=[r[var+'_'+x] for x in GEOM]
            assert min(prev,carry,innov,total)>=0
            near(total,carry+innov+cross)
            assert abs(cross)<=2*sqrt(carry*innov)+1e-8
            if prev:
                near(gain,carry/prev)
            else:
                assert carry==0 and gain==''
            if k[-1]==2:
                assert prev==0
        geom[k]=r
    assert set(geom)=={p+(t,)for p in PLAN for t in STAGES}
    checked_paths=set()
    for r in read(BASE/'CHECKS.csv'):
        p=(r['condition'],r['basis'],int(r['seed']),r['arm'])
        assert p not in checked_paths
        checked_paths.add(p)
        assert int(r['stages'])==10 and int(r['readouts'])==30
        assert int(r['matched'])==sum(k[:4]==p for k in checked)
        cached=p in [('default','rrs',s,'adamw')for s in (0,1)]
        assert r['source']==('cache' if cached else 'factors')
        if cached:
            assert r['terminal_abs']=='' and int(r['train_loaded'])==int(r['test_loaded'])==0
        else:
            assert numeric(r['terminal_abs'])==0
            assert int(r['train_loaded'])==sum(geom[p+(t,)]['train_history']+2*geom[p+(t,)]['train_current'] for t in STAGES)
            assert int(r['test_loaded'])==sum(points[p+(t,'actual')]['samples'] for t in STAGES)
    assert checked_paths==set(PLAN)
    for g,t in product(TRIPLES,range(1,11)):
        block=[points[g+(a,t,c)] for a,c in product(ARMS,CELLS)]
        for f in ('old_n','new_n','samples'):
            assert len(set(r[f] for r in block))==1
        if t==1:
            assert len({r['hits']for r in block})==1
        for a in ARMS:
            R,S,J=[points[g+(a,t,c)]for c in CELLS]
            for before,after in ((R,S),(S,J)):
                for cat in ('old','new'):
                    n=before[cat+'_n']
                    gain,loss=(after['adj_'+cat+'_'+x]for x in ('gain','loss'))
                    assert gain<=n-before[cat+'_hits']and loss<=before[cat+'_hits']
                    assert after[cat+'_hits']-before[cat+'_hits']==gain-loss
                    assert after[cat+'_hits']-R[cat+'_hits']==after[cat+'_gain']-after[cat+'_loss']
            if t==2:
                assert all(R[f]==S[f]for f in COUNTS+ADJ+('old_margin','new_margin'))
            if t>=2:
                d=geom[g+(a,t)]
                if t>2:
                    last=geom[g+(a,t-1)]
                    near(d['mu_previous'],last['mu_total']*(t-2)/(t-1))
                    near(d['scatter_previous'],last['scatter_total'])
                    near(d['train_history'],last['train_history']+last['train_current'])
        if t>1:
            for f in ('clients','label_mi','mean_classes','train_current','train_history'):
                near(geom[g+('equal',t)][f],geom[g+('adamw',t)][f])
    return points,geom


def groups():
    for cond,b in sorted({p[:2] for p in PLAN}):
        seeds=sorted({p[2]for p in PLAN if p[:2]==(cond,b)})
        for s in seeds:
            yield cond,b,s,[s]
        if len(seeds)>1:
            yield cond,b,'mean',seeds


def contrast(R,S,J):
    # Each pair has fixed AdamW first, equal second.
    dr,ds,dj=(pair[1]-pair[0] for pair in (R,S,J))
    out=dict(delta_R=dr,delta_S=ds,delta_J=dj,H=dr-ds,L=ds-dj,
             reset_adamw=S[0]-R[0],reset_equal=S[1]-R[1],
             fresh_adamw=J[0]-S[0],fresh_equal=J[1]-S[1])
    near(dr,out['H']+out['L']+dj)
    near(out['H'],out['reset_adamw']-out['reset_equal'])
    near(out['L'],out['fresh_adamw']-out['fresh_equal'])
    return out


def scores(points):
    heads,windows,detail=[],[],[]
    assert ARMS==('adamw','equal')
    for cond,b,seed,ss in groups():
        info=dict(condition=cond,basis=b,seed=seed)
        for w,stages in list(WINDOWS.items())+[(str(t),[t])for t in STAGES]:
            metrics=METRICS if w!='T1-10' else ('all',)
            vals={}
            for a,c in product(ARMS,CELLS):
                g=[points[cond,b,s,a,t,c]for s,t in product(ss,stages)]
                vals[a,c]={m:mean(r[m]for r in g)for m in metrics}
                if not w.isdigit():
                    heads.append(dict(**info,window=w,arm=a,cell=c,
                                      **{m:vals[a,c].get(m,'') for m in METRICS}))
            for m in metrics:
                pairs=[[vals[a,c][m]for a in ARMS]for c in CELLS]
                result=contrast(*pairs)
                if w.isdigit():
                    detail.append(dict(**info,stage=int(w),metric=m,**result))
                else:
                    windows.append(dict(**info,window=w,metric=m,**result))
    save(BASE/'READOUT.csv',heads)
    save(BASE/'PAIRED_STAGE.csv',detail)
    save(BASE/'DECOMPOSITION.csv',windows)
    return windows,detail

def interactions(windows,stages):
    """Subtract already-paired contrasts, never mix unmatched seeds."""
    for table,col,dest in [(windows,'window','INTERACTION'),(stages,'stage','INTERACTION_STAGE')]:
        inds={(r['condition'],r['basis'],r['seed'],r[col],r['metric']):r for r in table}
        result=[]
        for k,r in inds.items():
            cond,basis,s,w,m=k
            if (cond,basis)==('default','rrs'):
                left,right=r,inds['default','pca',s,w,m]
                label='rrs_minus_pca'
            elif cond in ('alpha','partial'):
                assert s==2 and basis=='rrs'
                left,right=r,inds['default','rrs',s,w,m]
                label=cond+'_minus_default'
            else:
                continue
            d={f:left[f]-right[f]for f in FIELDS}
            near(d['delta_R'],d['delta_J']+d['L']+d['H'])
            result.append(dict(contrast=label,seed=s,**{col:w},metric=m,**d))
        save(BASE/(dest+'.csv'),result)


def geometry(geo):
    result=[]
    for c,b,s,ss in groups():
        for a in ARMS:
            for w,ts in WINDOWS.items():
                if w=='T1-10':
                    continue
                rows=[geo[c,b,j,a,t]for j,t in product(ss,ts)]
                info=dict(condition=c,basis=b,seed=s,arm=a,window=w,
                          label_mi=mean(r['label_mi']for r in rows),
                          mean_classes=mean(r['mean_classes']for r in rows),
                          train_current_sum=sum(r['train_current']for r in rows)/len(ss))
                for name in ('mu','scatter'):
                    for part in GEOM:
                        col=name+'_'+part
                        xs=[r[col]for r in rows if r[col]!='']
                        info[col]=mean(xs) if xs else ''
                        if part=='amplification':
                            info[name+'_expansions']=sum(x>1 for x in xs)
                            info[name+'_defined']=len(xs)
                    near(info[name+'_total'],sum(info[name+'_'+k]for k in ('propagated','innovation','cross')))
                result.append(info)
    save(BASE/'ENERGY.csv',result)


def run(folder=None):
    if folder:
        collect(folder)
    points,geo=data()
    windows,stages=scores(points)
    interactions(windows,stages)
    geometry(geo)
    for r in windows:
        if r['metric']=='all' and r['window']=='T2-10':
            print(r['condition'],r['basis'],r['seed'],*(f'{r[k]:+.4f}'for k in FIELDS[:5]))


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else None)
