"""Post-hoc arithmetic for the three primary interventions, from client counts only."""
from collections import defaultdict
from statistics import mean
from assess import BASE, HEADS, SIZES, read, write

# Only the prespecified primary in each study enters the across-study display.
STUDIES=(('J','shared_update_20261215'),('D','bounded_update_20261215'),
         ('C','output_envelope_20261215'))


def split(rows, candidate, reference='F'):
    """Return counts and exact contributions in pp; never treat slots as seeds."""
    def raw(arm,key):
        return [rows[arm,k][key] for k in range(10)]
    def count(arm,key):
        return sum(map(int,raw(arm,key)))
    def diff(key):
        return count(candidate,key)-count(reference,key)
    result={}
    for group in ('v','new','old'):
        assert raw(candidate,group+'_n')==raw(reference,group+'_n')
        n=count(reference,group+'_n')
        net=diff(group+'_hits')
        inside=diff(group+'_within')
        cross=-diff(group+'_stolen')
        held=diff(group+'_kept')
        fixed=diff(group+'_start_gained')
        assert net==inside+cross==held+fixed
        if reference=='F':
            assert net==count(candidate,group+'_fed_gained')-count(candidate,group+'_fed_lost')
        for key,x in (('n',n),('net',net),('inside',inside),('competition',cross),
                       ('keep',held),('correct',fixed)):
            result[group+'_'+key]=x
            if key!='n':
                result[group+'_'+key+'_pp']=100.*x/n
    denom=result['new_n']+result['old_n']
    for name in ('old','new'):
        result[name+'_contribution_pp']=100*result[name+'_net']/denom
    result['all_net']=result['old_net']+result['new_net']
    result['all_pp']=100*result['all_net']/denom
    assert abs(result['all_pp']-result['old_contribution_pp']-result['new_contribution_pp'])<1.e-10
    dm=[float(u)-float(v) for u,v in zip(raw(candidate,'v_margin'),raw(reference,'v_margin'))]
    dh=[int(u)-int(v) for u,v in zip(raw(candidate,'v_hits'),raw(reference,'v_hits'))]
    result.update(v_margin_up=sum(m>0 for m in dm),
                  v_margin_up_and_hit_up=sum(m>0 and h>0 for m,h in zip(dm,dh)),
                  v_margin_up_hit_same=sum(m>0 and h==0 for m,h in zip(dm,dh)),
                  v_margin_up_but_hit_down=sum(m>0 and h<0 for m,h in zip(dm,dh)),
                  v_hit_up=sum(h>0 for h in dh),v_hit_down=sum(h<0 for h in dh))
    return result


def capacity(src,out):
    """How much linear surplus can an output-wise restriction retain at best?"""
    earlier=BASE.parent/'bounded_update_20261215'
    def get(path,tag):
        return {(r['seed'],r['stage'],r['arm'],r.get('slot','')):r
                for r in read(path/(tag+'.csv'))}
    ref=get(earlier,'PRED')
    now=get(src,'PRED')
    d=get(earlier,'BOUNDS')
    other=get(src,'BOUNDS')
    rows=[]
    for i,t in sorted({(i,t) for i,t,a,k in now},key=lambda pair:tuple(map(int,pair))):
        for arm in ('F','D'):
            for j in range(10):
                key=(i,t,arm,str(j))
                assert all(abs(float(now[key][field])-float(ref[key][field]))<=1.e-7
                           for field in ('n','fraction','individual','pred_margin'))
        r=dict(seed=i,stage=t)
        for arm in ('D','P','T','C','R'):
            val=(d if arm=='D' else other)[i,t,arm,'']
            lo,hi=float(val['lower']),float(val['upper'])
            assert hi>=lo-1.e-7 and lo>0.
            r[arm+'_feasible']=lo
            r[arm+'_upper']=hi
        for a in ('P','T','C'):
            r[a+'_over_D_upper']=r[a+'_upper']/r['D_feasible']
        r['C_over_P_lower']=r['C_feasible']/r['P_upper']
        r['C_over_P_upper']=r['C_upper']/r['P_feasible']
        r['C_minus_R_lower']=r['C_feasible']-r['R_upper']
        rows.append(r)
    write(out/'CAPACITY.csv',rows)


def assemble(src=BASE,out=BASE):
    data=[]
    controls={}
    for name,folder in STUDIES:
        path=src if name=='C' else BASE.parent/folder
        store=defaultdict(dict)
        allowed={'F',name} if name!='C' else {'F',name,'D','Dh','Ds','Fs','T','P'}
        for row in read(path/'CLIENTS.csv'):
            if row['arm'] not in allowed:
                continue
            key=(int(row['seed']),int(row['stage']),row['head'])
            pos=(row['arm'],int(row['slot']))
            assert pos not in store[key]
            store[key][pos]=row
        assert set(store)=={(s,t,h) for s in (0,1) for t in SIZES for h in HEADS}
        for (s,t,h),rows in sorted(store.items()):
            for a in ('F','D') if name in ('D','C') else ('F',):
                # Count equality is checked at the slot level, not only on the pooled rates.
                for k in range(10):
                    col=(s,t,h,a,k)
                    obs=tuple(int(rows[a,k][g+'_'+m]) for g in ('v','new','old')
                              for m in ('n','hits','within','stolen','kept','start_gained'))
                    assert controls.setdefault(col,obs)==obs
            for z in (['F','D','Ds','Dh','Fs','P','T'] if name=='C' else ['F']):
                res=split(rows,name,z)
                assert (res['old_n'],res['new_n'])==SIZES[t]
                data.append(dict(seed=s,stage=t,head=h,arm=name,reference=z,**res))
    write(out/'DECOMPOSITION.csv',data)
    grouped=defaultdict(list)
    for row in data:
        for stage in ('mean',row['stage']):
            grouped[row['arm'],row['reference'],row['head'],stage].append(row)
    reduced=[]
    for (a,z,h,t),items in grouped.items():
        assert len(items)==(6 if t=='mean' else 2)
        sums={k:(mean if k.endswith('_pp') else sum)(r[k] for r in items) for k in res}
        reduced.append(dict(arm=a,reference=z,head=h,stage=t,points=len(items),**sums))
    write(out/'BY_STAGE.csv',reduced)
    capacity(src,out)
    print('Count identities checked for',len(data),'paired rows,',len(reduced),'summary rows')


if __name__=='__main__':
    assemble()
