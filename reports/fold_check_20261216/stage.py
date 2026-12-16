"""Two-fold all-seen validation from additive moments. No image loading."""
import numpy as np
import time
from scipy.linalg import cho_solve,cho_factor
from engine import add,extend,contrast,benefit,decompose,solve

D=768
REG=1./2304
CAP=32

def ridge(s,h):
    g,b,n=s
    t=b@h
    a=g.copy()
    a.flat[::len(a)+1]+=n.sum()*REG
    v=np.zeros_like(t)
    v[:D]=cho_solve(cho_factor(a[:D,:D],lower=True),t[:D])
    w=cho_solve(cho_factor(a,lower=True),t)
    err=max(np.max(abs(a@w-t)),np.max(abs(a[:D]@v-t[:D])))
    assert err<1e-7,err
    return v,w


def lda(s):
    g,b,n=s
    m=b[:D]/n
    cov=(g[:D,:D]-m@b[:D].T)/n.sum()
    cov.flat[::D+1]+=.1*np.trace(cov)/D+1.e-6
    w=cho_solve(cho_factor(cov,lower=True),m)
    return w,-.5*(w*m).sum(0)


def top(a,cap,positive=False):
    v,u=np.linalg.eigh((a+a.T)*.5)
    k=min(cap,len(v))
    if positive:k=min(k,int(np.sum(v>1e-12)))
    return u[:,len(v)-k:]@u[:,len(v)-k:].T,k


def inner(p,x):
    return float(np.einsum('ij,ij->',p,x))


def group_info(folds,models):
    matrices=[]
    energies=[]
    pieces=[]
    counts=[]
    for g in [0,1]:
        counts.append(sum(f[g][2].sum() for f in folds))
        energy=0.
        for i,fold in enumerate(folds):
            a,b=models[1-i]
            delta=b-a
            energy=energy+delta.T@(fold[g][0]@delta)
        energies.append(energy/counts[-1])
        e0=decompose(folds,[mm[0] for mm in models],g)
        e1=decompose(folds,[mm[1] for mm in models],g)
        matrix,avg,dev,cross=[e0[k]-e1[k] for k in range(4)]
        assert np.max(np.abs(matrix-avg-dev-cross))<1.e-8
        matrices.append((matrix+matrix.T)*.5)
        pieces.append((avg,dev,cross))
    return matrices,energies,counts,pieces


def scalar(mats,eng):
    # Coefficients of gain(e) = linear*e - quadratic*e^2.
    a=np.array([np.trace(m+v) for m,v in zip(mats,eng)])
    b=np.array([np.trace(v) for v in eng])
    choices=[0.,1.]
    for x,y in zip(a,b):
        if y>0:choices.append(float(np.clip(.5*x/y,0.,1.)))
    if b[0]!=b[1]:
        choices.append(float(np.clip((a[0]-a[1])/(b[0]-b[1]),0.,1.)))
    return max(choices,key=lambda r:min(a*r-b*r*r))


def choose(stage,splits,h,tag,diagnostics):
    models=[ridge(add(*fold),h) for fold in splits]
    mats,energy,count,terms=group_info(splits,models)
    one=[]
    pr,info=solve(*mats,CAP,info_one=one)
    diag=dict(seed=0,stage=stage,arm=tag,**info,rank1=one[0],
              proj_error=float(np.max(np.abs(pr@pr-pr))),
              old_n=int(count[0]),new_n=int(count[1]))
    assert info['duality_gap']<1.e-7 and diag['proj_error']<1.e-7
    for i,name in enumerate(['old','new']):
        for k,v in zip(('average','disagreement','cross'),terms[i]):
            diag[name+'_'+k]=inner(pr,v)
        assert abs(inner(pr,mats[i])-sum(inner(pr,m) for m in terms[i]))<1.e-8
    diagnostics.append(diag)
    return pr,info['rank'],mats,energy,count,terms


def train(stages,checks,log,save,guard):
    # Isolate fitting from evaluation. Only cumulative sums survive each step.
    np.seterr(over='raise',invalid='raise',divide='raise')
    started=time.time()
    out=[]
    diag=[]
    design=[]
    history=stages[0]
    stages[0]=None
    for t in range(2,11):
        guard()
        tic=time.time()
        h=contrast(20*t)
        current=stages[t-1]
        stages[t-1]=None
        pair=[[(extend(history[a][f],20),current[a][f]) for f in [0,1]] for a in range(4)]
        total=add(*[add(*f) for f in pair[0]])
        assert int(total[2].sum())==sum(q['fit'] for q in checks[:t])
        a,b=ridge(total,h)
        diff=b-a
        pr,rank,mat,eng,ns,terms=choose(t,pair[0],h,'G',diag)
        log('chosen',t,'rank',rank,'gain',diag[-1]['value'])
        weights={'A':(a@h.T,None),'B':(b@h.T,None),'L':lda(total)}
        stats={'A':(0,0.),'B':(20*t-1,1.),'L':('','')}
        def project(name,p,q):
            weights[name]=((a+diff@p)@h.T,None)
            stats[name]=(int(q),'')
        project('G',pr,rank)
        # For nested ridge, training loss decrease for each direction is
        # diff.T @ (G+lambda*n I) @ diff, equivalently diff.T @ X.T @ Y @ h.
        train_gain=diff.T@(total[1]@h)
        calc=diff.T@(total[0]@diff+REG*total[2].sum()*diff)
        assert np.max(abs(train_gain-calc))<1e-7
        for name,q in [('C',rank),('C32',CAP)]:
            project(name,*top(train_gain,q))
        c=scalar(mat,eng)
        et=eng[0]*ns[0]+eng[1]*ns[1]
        ratio=inner(pr,et)/np.trace(et) if np.trace(et)>0 else 0.
        assert -1.e-8<=ratio<=1.+1.e-8
        amp=float(np.sqrt(np.clip(ratio,0,1)))
        for k,v in [('D',c),('Dmatch',amp)]:
            weights[k]=((a+v*diff)@h.T,None)
            stats[k]=('',float(v))
        project('E',*top((mat[0]*ns[0]+mat[1]*ns[1])/sum(ns),CAP,True))
        no_cross=[mat[i]-terms[i][2] for i in [0,1]]
        hp,hinf=solve(*no_cross,CAP,exact_rank=rank)
        assert hinf['duality_gap']<1.e-7
        project('H',hp,rank)
        for r in range(1,4):
            p,q,*_=choose(t,pair[r],h,'F'+str(r),diag)
            project('F'+str(r),p,q)
        assert len(weights)==13
        for name,(k,eta) in stats.items():
            design.append(dict(seed=0,stage=t,arm=name,rank=k,eta=eta))
        out.append(weights)
        history=[[add(*f) for f in folds] for folds in pair]
        del pair,total,current
        save('DIRECTIONS.csv',diag)
        save('SETTINGS.csv',design)
        log('solved',t,'seconds',round(time.time()-tic,2),'elapsed',round(time.time()-started,2),'disk',guard())
    return out


def evaluate(out,heldout,log,save):
    rows=[]
    swaps=[]
    for t,weights in enumerate(out,2):
        x=np.concatenate([v[0] for v in heldout[1:t]])
        y=np.concatenate([v[1] for v in heldout[1:t]])
        assert min(y)>=20 and max(y)<20*t
        nold=20*(t-1)
        old=(y<nold)
        new=~old
        truth=np.eye(20*t)[y]-1./(20*t)
        all_hits={}
        for key,(w,b) in weights.items():
            z=x[:,:len(w)]@w
            if b is not None:z+=b
            assert np.isfinite(z).all()
            winner=z.argmax(1)
            hits=(winner==y)
            all_hits[key]=hits
            oi=z[:,:nold].argmax(1)
            ni=z[:,nold:].argmax(1)+nold
            prev=int((hits&old).sum())
            fresh=int((hits&new).sum())
            left=int(old.sum())
            right=int(new.sum())
            err=((truth-z)**2).sum(1)
            row=dict(seed=0,stage=t,arm=key,n=len(y),hits=int(hits.sum()),old_n=left,new_n=right,
                     old_hits=prev,new_hits=fresh,old_in=int(((oi==y)&old).sum()),new_in=int(((ni==y)&new).sum()),
                     old_to_new=int(((winner>=nold)&old).sum()),new_to_old=int(((winner<nold)&new).sum()),
                     acc=100.*hits.mean(),old=100.*prev/left if left else '',new=100.*fresh/right,
                     loss=float(err.mean()) if key!='L' else '',
                     old_loss=float(err[old].mean()) if left and key!='L' else '',
                     new_loss=float(err[new].mean()) if key!='L' else '')
            assert row['hits']==prev+fresh and prev<=row['old_in'] and fresh<=row['new_in']
            rows.append(row)
        for ref,arm in [('A','B')]+[(k,'G') for k in weights if k!='G']:
            l,r=all_hits[ref],all_hits[arm]
            lost=l&~r
            gained=~l&r
            swaps.append(dict(seed=0,stage=t,ref=ref,arm=arm,n=len(y),
                              lost=int(lost.sum()),gained=int(gained.sum()),
                              lost_old=int((lost&old).sum()),gained_old=int((gained&old).sum()),
                              lost_new=int((lost&new).sum()),gained_new=int((gained&new).sum()),
                              net_pp=float(100.*(r.mean()-l.mean())),
                              either_pp=float(100.*gained.mean())))
        log('audited',t,'samples',len(y),'hits',{k:int(z.sum()) for k,z in all_hits.items()})
    save('PER_STAGE.csv',rows)
    save('SWAPS.csv',swaps)
