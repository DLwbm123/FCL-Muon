"""Do training-side comparisons rank rebuilt held-out hits? Descriptive, no model selection."""
from itertools import combinations
from statistics import mean
from assess import BASE, read, write, SIZES
from decompose import STUDIES

SIGNALS=('linear',)+tuple(head+'_'+field for head in ('frozen','rebuilt')
                          for field in ('margin','neg_loss','hits','within'))


def orientation(a,b):
    return int(a>b)-int(a<b)


def diagnose(src=BASE,out=BASE):
    raw=[]
    for main,folder in STUDIES:
        path=src if main=='C' else BASE.parent/folder
        group=('F',main,'R','M','S','N','I','L')
        # Intentionally no old_*, new_* or test-derived columns.
        fields=('q_n','q_hits','q_within','q_margin','q_loss','v_n','v_hits','v_within','v_stolen')
        points={(int(r['seed']),int(r['stage']),r['head'],r['arm']):
                    {k:float(r[k]) for k in fields} for r in read(path/'POINTS.csv') if r['arm'] in group}
        pred={(int(r['seed']),int(r['stage']),r['arm'],int(r['slot'])):float(r['fraction'])
              for r in read(path/'PRED.csv') if r['arm'] in group}
        for s in (0,1):
            for t in SIZES:
                def point(a,head='rebuilt'):
                    return points[s,t,head,a]
                assert len({(point(a)['v_n'],point(a)['q_n']) for a in group})==1
                def metrics(a):
                    linear=min(pred[s,t,a,k]-(0. if main=='J' else pred[s,t,'F',k]) for k in range(10))
                    val=dict(linear=linear)
                    for head in ('frozen','rebuilt'):
                        q=point(a,head)
                        assert q['q_n']==point(a)['q_n']
                        val[head+'_margin']=q['q_margin']
                        val[head+'_neg_loss']=-q['q_loss']
                        val[head+'_hits']=q['q_hits']
                        val[head+'_within']=q['q_within']
                    assert tuple(val)==SIGNALS
                    return val
                scores={a:metrics(a) for a in group}
                for a,b in combinations(group,2):
                    def difference(k):
                        return int(point(a)[k]-point(b)[k])
                    hit=difference('v_hits')
                    internal=difference('v_within')
                    interference=-difference('v_stolen')
                    assert hit==internal+interference
                    raw.append(dict(main=main,seed=s,stage=t,a=a,b=b,scope='vs_F' if a=='F' else 'within',
                                    hit=hit,internal=internal,interference=interference,
                                    **{m:orientation(scores[a][m],scores[b][m]) for m in scores[a]}))
    assert len(raw)==len(STUDIES)*6*28
    write(out/'ORDER_PAIRS.csv',raw)
    result=[]
    for arm,_ in STUDIES:
        for scope in ('vs_F','within'):
            for target in ('hit','internal','interference'):
                for signal in SIGNALS:
                    rows=[r for r in raw if r['main']==arm and r['scope']==scope]
                    valid=[r for r in rows if r[target]!=0]
                    def compare(r):
                        return orientation(r[target],0)*r[signal]
                    def quality(u):
                        return mean((compare(r)+1.)/2. for r in u) if u else None
                    starts=[quality([r for r in valid if (r['seed'],r['stage'])==(i,t)])
                            for i in (0,1) for t in SIZES]
                    use=[v for v in starts if v is not None]
                    result.append(dict(main=arm,scope=scope,target=target,signal=signal,
                                       pairs=len(rows),target_ties=len(rows)-len(valid),
                                       correct=sum(compare(r)==1 for r in valid),
                                       forecast_ties=sum(compare(r)==0 for r in valid),
                                       wrong=sum(compare(r)==-1 for r in valid),pooled=quality(valid),
                                       starts=len(use),mean_by_start=mean(use) if use else None,
                                       starts_above_half=sum(v>.5 for v in use)))
    write(out/'ORDERING.csv',result)
    print('Q to V comparisons',len(raw),'rows including ties')


if __name__=='__main__':
    diagnose()
