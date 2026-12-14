"""Post-training paired audit. No optimizer, no feedback from testing to a trajectory."""
import json
import os
import torch
from torch.nn.functional import linear
from fcl.adapter_factors import install_factors
from research.adamw_t10.pilot import centered_logits
from research.stat_ablation.oat import lda
from research.stat_ablation.oat_oracle import train_features,test_features
from research.stat_ablation.oat_replay import packed
from research.stat_ablation.runtime import setup,build
from heads import export
from measure import advance
from safety import ROOT,guard
from worker import anchor,folder,archive_checks,log


def n(a):
    return int(a.sum())


def labels(p,t):
    ids=[i for j in range(t) for i in p.ids('test',j)]
    assert len(ids)==len(set(ids))
    return (torch.tensor(ids),torch.tensor([p.manifest['labels']['test'][i] for i in ids]))


def score(z,y,means,state,t):
    _,w,b=lda(means,state['scatter'],state['counts'].sum())
    logits=linear(z.float().cuda(),w.float().cuda(),b.float().cuda()).cpu()
    assert torch.isfinite(logits).all()
    cut=20*(t-1)
    old=y<cut
    new=~old
    pred=logits.argmax(1)
    hits=pred==y
    within=hits.clone()
    if cut:
        within[old]=logits[old,:cut].argmax(1)==y[old]
    within[new]=logits[new,cut:].argmax(1)+cut==y[new]
    assert not (hits & ~within).any()
    record=dict(samples=len(y),hits=n(hits),old_n=n(old),new_n=n(new),
                old_hits=n(old&hits),new_hits=n(new&hits),
                old_within_hits=n(old&within),new_within_hits=n(new&within),
                old_to_new=n(old&(pred>=cut)),new_to_old=n(new&(pred<cut)),
                centered_hits=n(centered_logits(logits,20).argmax(1)==y))
    # 0 hit, 1 within correct but stolen, 2 within error.
    outcome=(~hits).long()+(~within).long()
    return record,outcome


@torch.no_grad()
def replay(seed,arm,ref):
    source=anchor(seed)
    os.environ['STUDY_ROOT']=str(source)
    clock=json.loads((ROOT/'clock.json').read_text())
    clock['deadline']-=180
    p=build(clock)
    p.out=ROOT
    os.environ['STUDY_ROOT']=str(ROOT)
    cp=torch.load(source/'src/runs/rrs_shared/T1.pt',map_location='cpu',weights_only=False)
    assert cp['identity']==p.identity and cp['config']==p.cfg
    p.model.add_head(20)
    p.model.load_state_dict(cp['model'],strict=True)
    for name,a in p.model.adapters.items():
        a.merged=cp['merged_flags'][name]
        assert a.merged
    p.model.eval()
    state=cp['state']['stat_branches']['full']
    means=state['means']
    del cp
    storage=folder(seed) if arm=='F' else ROOT/str(seed)
    rows={}
    for t in range(1,11):
        guard()
        if t>1:
            before=train_features(p,t)
            params=torch.load(storage/f'factors_{t:02}.pt',map_location='cpu',weights_only=True)
            install_factors(p.model,params,t)
            after=train_features(p,t)
            state,means=advance(packed(p,before,after,t),before,after,state,means,20)
            assert int(state['counts'].sum())==sum(len(p.ids('train',i)) for i in range(t))
            del before,after
        z,y=test_features(p,t)
        ix,target=labels(p,t)
        assert torch.equal(y,target)
        metrics,outcome=score(z,y,means,state,t)
        assert metrics['samples']==int(ref[t]['samples'])
        if t==1:
            initial_replay=metrics['hits']
            metrics.update(hits=int(ref[1]['hits']),new_hits=int(ref[1]['hits']),
                           new_within_hits=int(ref[1]['hits']),centered_hits=int(ref[1]['hits']))
        else:
            base=ref[t] if arm=='F' else json.loads((storage/f'stage{t:02}.json').read_text())['counts']
            check=['hits','samples','old_n','new_n','old_hits','new_hits','old_to_new','new_to_old','old_within_hits']
            mismatches={k:(metrics[k],base[k]) for k in check if metrics[k]!=int(base[k])}
            assert not mismatches,(seed,arm,t,mismatches)
            assert torch.equal(rows[t-1][0],ix[:metrics['old_n']])
            p.model.eval()
            for a in p.model.adapters.values():
                a.merge()
        rows[t]=(ix,y,outcome,dict(seed=seed,arm=arm,stage=t,**metrics,t1_merged_hits=initial_replay))
        log('verified replay',seed,arm,t,metrics['hits'],guard())
    assert p.accesses['train_loaded']==2*sum(len(p.ids('train',j)) for j in range(1,10))
    assert p.accesses['test_loaded']==sum(int(ref[t]['samples']) for t in range(1,11))
    return rows


def paired(seed,traces):
    scores,flows,history=[],[],[]
    for t in range(1,11):
        ix,truth,f,rf=traces['F'][t]
        ix2,y,w,rw=traces['W'][t]
        assert torch.equal(ix,ix2) and torch.equal(truth,y)
        if t==1:
            assert torch.equal(f,w)
        for name,row in [('F',rf),('W',rw)]:
            z=traces[name][t][2]
            prev=traces[name][t-1][2] if t>1 else torch.zeros(0,dtype=torch.long)
            common=(traces['F'][t-1][2]==0)&(traces['W'][t-1][2]==0) if t>1 else prev.bool()
            assert len(prev)==row['old_n']
            kept=(z[:len(prev)]==0)
            summary=dict(prior_hits=n(prev==0),prior_kept=n((prev==0)&kept),
                         prior_lost=n((prev==0)&~kept),prior_gained=n((prev!=0)&kept),
                         common_hits=n(common),common_kept=n(common&kept))
            assert summary['prior_kept']+summary['prior_gained']==row['old_hits']
            scores.append(dict(**row,**summary))
            for source in range(1,t+1):
                mask=(truth//20==source-1)
                base=traces[name][source]
                seen=base[1]//20==source-1
                assert torch.equal(base[0][seen],ix[mask])
                positive=base[2][seen]==0
                current=z[mask]==0
                history.append(dict(seed=seed,arm=name,stage=t,source=source,samples=n(mask),
                          hits=n(current),source_hits=n(positive),kept=n(positive&current),
                          lost=n(positive&~current),recovered=n(~positive&current)))
        for group,m in [('old',truth<20*(t-1)),('new',truth>=20*(t-1))]:
            mat=torch.bincount(3*f[m]+w[m],minlength=9).reshape(3,3)
            assert int(mat.sum())==int(rf[group+'_n'])
            changes={a+'_to_'+b:int(mat[i,j]) for i,a in enumerate('HJI') for j,b in enumerate('HJI')}
            assert int(mat[0].sum())==rf[group+'_hits'] and int(mat[:,0].sum())==rw[group+'_hits']
            flows.append(dict(seed=seed,stage=t,group=group,samples=n(m),**changes,
                    net_hits=rw[group+'_hits']-rf[group+'_hits'],
                    direct=changes['J_to_H']-changes['H_to_J'],
                    other=changes['I_to_H']-changes['H_to_I']))
    return scores,flows,history


def main():
    guard()
    setup()
    seed=int(os.environ['RUN_SEED'])
    ref=archive_checks(seed)
    assert all((ROOT/f'done.0.{i}').is_file() for i in (0,1,2))
    traces={arm:replay(seed,arm,ref) for arm in ['F','W']}
    tables=paired(seed,traces)
    for group,table in zip(('scores','flows','cohorts'),tables,strict=True):
        export(ROOT/f'{group}_{seed}.csv',table)
    log('paired',seed,[len(g) for g in tables],guard())


if __name__=='__main__':
    main()
