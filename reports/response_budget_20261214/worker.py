"""Read-only counterfactuals on six saved sets of 10 client endpoints."""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as fn

import probe as prev
from probe import base, replay, ROOT, guard, install, read, export, log
from solve import ARMS, HEADS, GROUPS, selfcheck, form, select

LAST=Path(os.environ['LAST']).resolve()
assert Path(prev.__file__).resolve().parent==LAST!=ROOT


def construct(p,t,key,support,history,weights):
    packets=p.packets.copy()
    prior,checks,local=base.rebuild(p,key,history,support,weights)
    p.packets=packets
    inputs=base.previous.blocks_for(p,history,local)
    assert not p.packets
    assert p.s['history'].committed==set(range(t-1))
    records={r['task']:r['samples'] for r in p.s['stats_records'] if r['kind']=='RRS'}
    assert records[t-1]==sum(map(len,support))
    n=len(p.ids('train',0))
    for j in range(1,t-1):
        original,_=replay.split_support_query(p.manifest,j,10,20,76103)
        assert records[j]==sum(map(len,original))
        n+=records[j]
    tokens=n*p.model.backbone.patch_embed.num_patches
    h,aa=[],[]
    for name,a in p.model.adapters.items():
        basis=a.A.detach().cpu().double().numpy()
        hist=p.s['history'].raw[name].double().cpu().numpy()
        gram=(basis@hist@basis.T)/tokens
        h.extend([.5*(gram+gram.T)]*2)
        aa.extend([basis@basis.T]*2)
    cells,diag,blocks,modes=form(inputs,weights,np.stack(h),np.stack(aa),prior)
    info=dict(history_n=n,history_tokens=tokens,current_tokens=sum(p.tokens),
              scale_error=checks['W_high']['ref_scale_error'],
              solver_error=checks['W_high']['least_squares_error'])
    return cells,diag,blocks,modes,info


def score(head,features,g):
    metrics,hit=prev.score(head,features,g)
    _,w,b=head
    x,y=features
    logits=fn.linear(x.double(),w,b)
    cut=len(w)-20
    inside=logits[:,:cut].argmax(1) if g=='old' else logits[:,cut:].argmax(1)+cut
    within=(inside==y).cpu().numpy()
    status=(~hit).astype(np.int64)+(~within).astype(np.int64)
    assert int((status==1).sum())==metrics['stolen']
    return metrics,status


def bind(p,t,older,means,fixed,support,fit,query,cells,diag):
    cache=prev.prepare(p,support)
    pi,qi=prev.positions(support,fit,query)
    heads,audit,results,choices={},{},{},{}
    for arm in ARMS:
        guard()
        install(p,cells[arm])
        post=[(z.cpu(),y.cpu()) for z,y in (prev.embed(p,unit) for unit in cache)]
        sub=prev.subset(post,pi)
        if arm=='start':
            pre,sub_pre=post,sub
        temp,dp=prev.head_from_pairs(p,t,older,means,sub_pre,sub)
        final,ds=prev.head_from_pairs(p,t,older,means,pre,post)
        heads[arm]=dict(frozen=fixed,rebuilt=final)
        audit[arm]=dict(fit_n=dp[0],fit_min=dp[1],fit_error=dp[2],fit_shift=dp[3],
                        support_n=ds[0],support_min=ds[1],support_error=ds[2],support_shift=ds[3])
        for k,(z,y) in enumerate(prev.subset(post,qi)):
            part=z.to(p.device),y.to(p.device)
            results['rebuilt',arm,'q',k]=score(temp,part,'q')
            results['frozen',arm,'q',k]=score(fixed,part,'q')
    locks=[]
    for h in HEADS:
        hits={a:sum(results[h,a,'q',k][0]['hits'] for k in range(10)) for a in ARMS}
        choices[h]=select(hits,diag)
        for a in ARMS:
            locks.append(dict(head=h,arm=a,q_n=sum(map(len,query)),q_hits=hits[a],
                      selected=choices[h],scale=diag[a]['scale'],multiplier=diag[a]['multiplier'],
                      read_test=0))
    return heads,audit,results,locks,choices


def verify(key,records):
    control={(x['head'],x['arm'],int(x['slot'])):x for x in read(LAST/f'clients_{key}.csv')}
    earlier={(x['arm'],int(x['slot'])):x for x in read(prev.PRIOR/f'clients_{key}.csv')}
    worst=0.
    for row in records:
        h,a,k=row['head'],row['arm'],row['slot']
        refs=[]
        if a in ('start','F','W'):
            refs.append((control[h,'F1' if a=='F' else a,k],GROUPS))
        if a=='M' and h=='frozen':
            refs.append((earlier['W_low',k],('v','old','new')))
        for r,groups in refs:
            assert row['fit']==int(r['fit']) and row['query']==int(r['query'])
            assert abs(row['weight']-float(r['weight']))<=1.e-12
            for g in groups:
                for name in ('n','hits','within','cross','stolen','start_lost','start_gained',
                             'kept','fed_lost','fed_gained'):
                    col=g+'_'+name
                    assert row[col]==int(r[col]),(key,a,h,k,col,row[col],r[col])
                worst=max(worst,abs(row[g+'_loss']-float(r[g+'_loss'])))
    assert worst<=1.e-7,worst
    return worst


def collect(results,fit,query,weights,choices,groups):
    rows,flows,cohorts=[],[],[]
    for h in HEADS:
        for a in ARMS:
            for k in range(10):
                row=dict(head=h,arm=a,slot=k,fit=len(fit[k]),query=len(query[k]),
                         weight=weights[k],selected=choices[h])
                for g in GROUPS:
                    def point(arm):
                        metrics,status=results[h,arm,g,k]
                        return metrics,status==0
                    values=base.paired(point(a),point('start'),point('F'))
                    row.update({g+'_'+name:v for name,v in values.items()})
                rows.append(row)
            for g in ('v','old','new'):
                def outcome(arm):
                    return np.concatenate([results[h,arm,g,k][1] for k in range(10)])
                z=outcome(a)
                f,w=outcome('F'),outcome('W')
                for ref in ('F','W','H','D'):
                    old=outcome(ref)
                    matrix=np.bincount(3*old+z,minlength=9).reshape(3,3)
                    flow={i+'_to_'+j:int(matrix[x,y]) for x,i in enumerate('HJI')
                          for y,j in enumerate('HJI')}
                    flows.append(dict(head=h,arm=a,group=g,reference=ref,n=len(z),**flow,
                       kept_W_rescues=int(((f!=0)&(w==0)&(z==0)).sum()),
                       recovered_W_losses=int(((f==0)&(w!=0)&(z==0)).sum()),
                       broke_common=int(((f==0)&(w==0)&(z!=0)).sum())))
                if g=='old':
                    start=outcome('start')
                    for src in np.unique(groups):
                        mask=(groups==src)
                        cohorts.append(dict(head=h,arm=a,source=int(src),samples=int(mask.sum()),
                             hits=int((mask&(z==0)).sum()),within=int((mask&(z!=2)).sum()),
                             start_hits=int((mask&(start==0)).sum()),
                             kept=int((mask&(z==0)&(start==0)).sum())))
    return rows,flows,cohorts


def trial(p,seed,t,older,means,history,ref):
    assert not torch.is_grad_enabled()
    p.model.eval()
    assert all(not b.count_nonzero() for b in p.model.b_parameters())
    key=f'{seed}_{t:02d}'
    def write(tag,rows):
        table=[dict(seed=seed,stage=t,**row) for row in rows]
        path=ROOT/f'{tag}_{key}.csv'
        if tag=='lock' and path.is_file():
            assert read(path)==[{k:'' if v is None else str(v) for k,v in r.items()} for r in table]
        else:
            export(path,table)
    before=p.accesses['test_loaded']
    support,fit,query,val,weights=replay.groups(p,seed,t)
    fixed=replay.readout(p,fit,older,means)
    cells,diag,blocks,modes,info=construct(p,t,key,support,history,weights)
    log('solved',key,diag['D']['multiplier'],diag['D']['history_ratio'],guard())
    heads,checks,results,locks,choices=bind(p,t,older,means,fixed,support,fit,query,cells,diag)
    assert p.accesses['test_loaded']==before
    write('lock',locks)
    write('blocks',blocks)
    write('modes',modes)
    log('locked',key,choices,guard())
    cache=base.data(p,t,support,val)
    assert p.accesses['test_loaded']-before==sum(base.SIZES[t])
    groups=np.concatenate([cache['old',k][1].cpu().numpy()//20+1 for k in range(10)])
    assert set(groups)==set(range(1,t))
    for a in ARMS:
        guard()
        install(p,cells[a])
        for (g,k),batch in cache.items():
            features=prev.embed(p,batch)
            for h in HEADS:
                results[h,a,g,k]=score(heads[a][h],features,g)
        counts=[sum(results[h,a,g,k][0]['hits'] for k in range(10))
                for h in HEADS for g in ('v','old','new')]
        log('counts',key,a,*counts)
    rows,flows,cohorts=collect(results,fit,query,weights,choices,groups)
    assert len(rows)==20*len(ARMS)
    err=verify(key,rows)
    write('flows',flows)
    write('cohorts',cohorts)
    write('check',[dict(arm=a,**ref,**info,**diag[a],**checks[a],ref_loss_max_abs=err,
              train_steps=0,old_test=base.SIZES[t][0],new_test=base.SIZES[t][1],
              peak_bytes=torch.cuda.max_memory_allocated()) for a in ARMS])
    write('clients',rows)
    log('point complete',key,len(rows),err,guard())


if __name__=='__main__':
    assert __debug__ and tuple(replay.TARGETS)==(2,5,10)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7' and torch.cuda.device_count()==1
    assert 'PRO 5000' in torch.cuda.get_device_name(0)
    uuid=getattr(torch.cuda.get_device_properties(0),'uuid',None)
    if uuid is not None:
        assert str(uuid).lower().removeprefix('gpu-')==os.environ['DEVICE_UUID'].lower().removeprefix('gpu-')
    replay.Runner=base.ReadOnly
    base.trial=trial
    locks=replay.exclusive()
    replay.setup()
    selfcheck()
    for seed in (0,1):
        base.run(seed)
        torch.cuda.empty_cache()
    log('complete',guard())
