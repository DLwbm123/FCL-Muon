"""One-round forks of immutable real endpoints. No training entrypoint."""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as fn

import probe as prev
from probe import base, replay, guard, ROOT, export, install, read, log
from measure import nested_basis
from research.stat_ablation.statistics import merge
from research.stat_ablation.oat import lda
from criteria import HEADS, GROUPS, ARMS, ANGLES, CONTROLS, SOURCES
from rotation import Angles
from geometry import client, margins
from feedback import SIDES, Selector, vector

LAST=Path(os.environ['LAST']).resolve()
assert LAST!=ROOT and Path(prev.__file__).resolve().parent==LAST
REFERENCE={'F':'F1','W':'W','proj':'proj'}


def construct(p,t,key,history,support,weights):
    packets=p.packets.copy()
    old,checks,local=base.rebuild(p,key,history,support,weights)
    p.packets=packets
    blocks=base.previous.blocks_for(p,history,local)
    assert not p.packets
    # T1 uses all train inputs. Subsequent RRS sums only include each support set.
    assert p.s['history'].committed==set(range(t-1))
    records={r['task']:r['samples'] for r in p.s['stats_records'] if r['kind']=='RRS'}
    assert records[t-1]==sum(map(len,support))
    n=len(p.ids('train',0))
    for j in range(1,t-1):
        original,_=replay.split_support_query(p.manifest,j,10,20,76103)
        assert records[j]==sum(map(len,original))
        n+=records[j]
    tokens=n*p.model.backbone.patch_embed.num_patches
    bases,h=[],[]
    for name,a in p.model.adapters.items():
        basis=a.A.detach().cpu().double().numpy()
        hist=p.s['history'].raw[name].double().cpu().numpy()
        gram=(basis@hist@basis.T)/tokens
        bases.extend([basis]*2)
        h.extend([.5*(gram+gram.T)]*2)
    track=Angles(blocks,weights,h,np.stack(bases),old['F_low'],old['W_high'])
    audit=dict(history_images=n,history_tokens=tokens,current_tokens=sum(p.tokens),
               scale_error=checks['W_high']['ref_scale_error'],
               solver_error=checks['W_high']['least_squares_error'])
    return track,audit


def calibrator(p,t,older,means,pre,post):
    packets=replay.packed(p,pre,post,t)
    state,centers=replay.advance(packets,pre,post,older,means,20)
    count=state['counts'].sum()
    _,w,b=lda(centers,state['scatter'],count)
    n_old=older['counts'].sum()
    z,y=(torch.cat(group) for group in zip(*post,strict=True))
    ids=y-len(means)
    n=torch.bincount(ids,minlength=20)
    assert len(n)==20 and min(n)>0 and torch.equal(n.double(),state['counts'][-20:])
    assert int(count)==int(n_old)+len(y)
    exact=torch.zeros(20,768,dtype=torch.double).index_add_(0,ids,z.double())/n[:,None]
    err=float((exact-centers[-20:]).abs().max())
    assert err<=1e-6 and torch.isfinite(w).all() and torch.isfinite(b).all()
    basis=nested_basis()[:,:64].contiguous()
    again,_,_,info,(tr,_)=merge(packets,older,basis,mode='full',return_map=True)
    assert torch.equal(again['scatter'],state['scatter'])
    ridge=info['ridge_s']
    cov=tr@older['scatter']@tr.T/n_old+ridge*torch.eye(len(tr),dtype=tr.dtype)
    sd,rev,risk=margins(w.numpy(),b.numpy(),centers[:-20].numpy(),cov.numpy(),older['counts'].numpy())
    assert np.isfinite(sd).all() and np.isfinite(rev).all() and np.isfinite(risk)
    # Independent LDA identity for the reverse distance, checked before use.
    reverse=.5*((centers[-20:,None]-centers[None,:-20])*(w[-20:,None]-w[None,:-20])).sum(-1)
    delta=np.max(np.abs(reverse.numpy()/sd[:,:-20]-rev))
    assert delta<1e-8
    audit=dict(fit_n=len(y),fit_min=int(n.min()),fit_error=err,fit_ridge=ridge,
        fit_shift=float((centers[:-20]-means).norm(dim=1).mean()),
        min_sd=float(sd.min()),reverse_error=delta,reverse_avg=float(rev.mean()))
    return (None,w.to(p.device),b.to(p.device)),(sd,rev,risk),audit


def scores(head,features,group):
    """Return only aggregate metrics and masks. Masks never leave memory."""
    data,correct=prev.score(head,features,group)
    _,w,b=head
    cut=len(w)-20
    z,y=features
    raw=fn.linear(z.double(),w,b)
    within=(raw[:,:cut].argmax(1)==y if group=='old' else raw[:,cut:].argmax(1)+cut==y)
    stolen=within.cpu().numpy() & ~correct
    assert int(stolen.sum())==data['stolen']
    return data,correct,stolen


def quality(head,features,stats,ref):
    _,w,b=head
    z,y=features
    s=fn.linear(z.double(),w,b).cpu().numpy()
    sd,rev,_=stats
    both=client(s,y.cpu().numpy(),sd,rev,ref[1])
    single=client(s,y.cpu().numpy(),sd,rev,rev)
    assert np.all(both[0]<=single[0]+1e-13)
    return dict(dual=both,single=single)


def calibrate(p,t,key,older,means,fixed,support,fit,query,track,weights):
    """No V/test arguments. All angles and same-angle checks are locked here."""
    cache=prev.prepare(p,support)
    pi,qi=prev.positions(support,fit,query)
    def sample():
        return [(z.cpu(),y.cpu()) for z,y in (prev.embed(p,unit) for unit in cache)]
    pre=sample()
    sub_pre=prev.subset(pre,pi)
    heads,checks,qdata,risks,stats,results,coeff={},{},{},{},{},{},{}
    def observe(a,u):
        guard()
        coeff[a]=u
        other=track.deploy(a,u)
        if other:
            heads[a],checks[a],stats[a]=heads[other],checks[other],stats[other]
            qdata[a],risks[a]=qdata[other],risks[other]
            for h in HEADS:
                for k in range(10):
                    results[h,a,'q',k]=results[h,other,'q',k]
            return
        install(p,track.cells[a])
        post=sample()
        temp,stats[a],diag=calibrator(p,t,older,means,sub_pre,prev.subset(post,pi))
        final,diag_s=prev.head_from_pairs(p,t,older,means,pre,post)
        heads[a]=dict(rebuilt=final,frozen=fixed,temp=temp)
        checks[a]=dict(**diag,support_n=diag_s[0],support_min=diag_s[1],support_error=diag_s[2],
                       support_shift=diag_s[3])
        risks[a]=stats[a][2]
        qdata[a]=[]
        for k,(z,y) in enumerate(prev.subset(post,qi)):
            part=z.to(p.device),y.to(p.device)
            obs=quality(temp,part,stats[a],stats['F'])
            qdata[a].append(obs)
            for h,head in (('rebuilt',temp),('frozen',fixed)):
                results[h,a,'q',k]=scores(head,part,'q')
            assert all(np.array_equal(x,y) for x,y in zip(obs['dual'][1:],results['rebuilt',a,'q',k][2:0:-1],strict=True))
        log('observed',key,a,round(risks[a],8),guard())

    for a,u in ANGLES.items():
        observe(a,u)
    selector=Selector(weights,qdata,risks)
    for a,raw in SOURCES.items():
        observe(raw,selector.suggest[raw])
        observe(a,selector.confirm(raw,qdata,risks))
    for a,ref in CONTROLS.items():
        observe(a,coeff[ref])
    for a in ('W','proj'):
        observe(a,None)
    assert set(track.cells)==set(ARMS)
    locked=[]
    for a in ARMS:
        u=coeff[a]
        pred=selector.predictions(None if a in CONTROLS else u)
        gains={s+'_gain':weights@vector(qdata['F'],qdata[a],s) for s in SIDES}
        if a in ('F','current','history'):
            assert abs(gains['dual_gain']-pred['dual_pred'])<=1e-10
        reason=selector.outcome.get(SOURCES.get(a,a))
        row=dict(arm=a,alpha=u[0] if u is not None else None,beta=u[1] if u is not None else None,
            source=SOURCES.get(a,CONTROLS.get(a)),decision=reason,**pred,**gains,
            risk=risks[a],risk_gain=risks['F']-risks[a],q_n=sum(map(len,query)),
            q_hits=sum(results['rebuilt',a,'q',k][0]['hits'] for k in range(10)),
            test_read_in_trial=0)
        locked.append(row)
    return selector,locked,checks,heads,stats,qdata,results


def paired(now,ref):
    data,h,j=now
    _,f,s=ref
    pair=dict(**data,gained=int((h&~f).sum()),lost=int((~h&f).sum()),
              saved=int((s&h).sum()),sacrificed=int((f&j).sum()),
              stayed_stolen=int((s&j).sum()))
    assert pair['gained']-pair['lost']==int(h.sum())-int(f.sum())
    return pair


def records(identity,fit,query,weights,results,qdata,vdata,temporary):
    gains={(label,s,a):vector(dataset['F'],dataset[a],s) for label,dataset in
           (('q',qdata),('v',vdata)) for s in SIDES for a in ARMS}
    for h in HEADS:
        for a in ARMS:
            for k in range(10):
                row=dict(**identity,head=h,arm=a,slot=k,weight=weights[k],fit=len(fit[k]),query=len(query[k]))
                for g in GROUPS:
                    now=results[h,a,g,k]
                    ref=results[h,'F',g,k]
                    data=paired(now,ref)
                    row.update({g+'_'+name:value for name,value in data.items()})
                for label in ('q','v'):
                    for s in SIDES:
                        row[label+'_'+s+'_gain']=gains[label,s,a][k] if h=='rebuilt' else None
                for name,value in paired(temporary[a,k],temporary['F',k]).items():
                    row['temp_'+name]=value if h=='rebuilt' else None
                yield row


def verify(key,rows):
    ref={(r['head'],r['arm'],int(r['slot'])):r for r in read(LAST/f'clients_{key}.csv')}
    worst=0.
    for r in rows:
        if r['arm'] not in REFERENCE:
            continue
        prevrow=ref[r['head'],REFERENCE[r['arm']],r['slot']]
        assert r['fit']==int(prevrow['fit']) and r['query']==int(prevrow['query'])
        assert abs(r['weight']-float(prevrow['weight']))<=1e-12
        for g in GROUPS:
            for name in ('n','hits','within','cross','stolen','fed_lost','fed_gained'):
                src=g+'_'+name
                assert r[g+'_'+name.removeprefix('fed_')]==int(prevrow[src]),(r['arm'],src,r['slot'])
            worst=max(worst,abs(r[g+'_loss']-float(prevrow[g+'_loss'])))
    assert worst<=1e-7
    return worst


def trial(p,seed,t,older,means,history,ref):
    assert not torch.is_grad_enabled()
    p.model.eval()
    assert all(not b.count_nonzero() for b in p.model.b_parameters())
    key=f'{seed}_{t:02d}'
    ident=dict(seed=seed,stage=t)
    before=p.accesses['test_loaded']
    support,fit,query,val,weights=replay.groups(p,seed,t)
    fixed=replay.readout(p,fit,older,means)
    track,audit=construct(p,t,key,history,support,weights)
    def write(tag,rows):
        rows=[dict(**ident,**r) for r in rows]
        path=ROOT/f'{tag}_{key}.csv'
        if tag=='lock' and path.exists():
            assert read(path)==[{k:('' if v is None else str(v)) for k,v in r.items()} for r in rows]
        else:
            export(path,rows)
    write('modes',track.modes)
    log('directions',key,len(track.modes),track.tangent2/track.total_u2,guard())
    choice,locked,checks,heads,stats,qdata,results=calibrate(
        p,t,key,older,means,fixed,support,fit,query,track,weights)
    assert p.accesses['test_loaded']==before
    write('system',choice.diagnostics)
    write('terms',choice.table)
    write('geometry',[dict(**track.summary(),**audit)])
    write('lock',locked)
    log('locked',key,choice.outcome,[(r['alpha'],r['beta']) for r in locked if r['arm']=='mgsa'],guard())
    cache=base.data(p,t,support,val)
    assert p.accesses['test_loaded']-before==sum(base.SIZES[t])
    temporary,vdata={},{}
    for a in track.cells:
        guard()
        same=track.info[a]['reuse']
        if same:
            vdata[a]=vdata[same]
            for g,k in cache:
                for h in HEADS:
                    results[h,a,g,k]=results[h,same,g,k]
                if g=='v':
                    temporary[a,k]=temporary[same,k]
            continue
        install(p,track.cells[a])
        vdata[a]=[]
        for (g,k),batch in cache.items():
            features=prev.embed(p,batch)
            for h in HEADS:
                results[h,a,g,k]=scores(heads[a][h],features,g)
            if g=='v':
                temporary[a,k]=scores(heads[a]['temp'],features,g)
                assert k==len(vdata[a])
                vdata[a].append(quality(heads[a]['temp'],features,stats[a],stats['F']))
        hits=[sum(results['rebuilt',a,g,k][0]['hits'] for k in range(10)) for g in ('v','old','new')]
        log('heldout',key,a,*hits)
    rows=list(records(ident,fit,query,weights,results,qdata,vdata,temporary))
    assert len(rows)==len(ARMS)*20
    err=verify(key,rows)
    write('check',[dict(arm=a,**ref,**track.info[a],**checks[a],ref_loss_max_abs=err,
                    train_steps=0,old_test=base.SIZES[t][0],new_test=base.SIZES[t][1],
                    peak_bytes=torch.cuda.max_memory_allocated()) for a in ARMS])
    export(ROOT/f'clients_{key}.csv',rows)
    log('point complete',key,len(rows),err,guard())


if __name__=='__main__':
    assert __debug__ and tuple(replay.TARGETS)==(2,5,10)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='7' and torch.cuda.device_count()==1
    replay.Runner=base.ReadOnly
    base.trial=trial
    locks=replay.exclusive()
    replay.setup()
    for seed in (0,1):
        base.run(seed)
        torch.cuda.empty_cache()
    log('complete',guard())
