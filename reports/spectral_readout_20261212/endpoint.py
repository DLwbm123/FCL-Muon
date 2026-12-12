"""One evaluation-only V0 audit after the irrevocable paired training decision."""
import csv
import json
import math
import os
from pathlib import Path
import time

import torch
from fcl.adapter_factors import install_factors
from research.stat_ablation.oat_oracle import train_features,test_features,oracle
from research.stat_ablation.runtime import setup,build
from forward import exclusive,origin
from heads import score,export,FIELDS
from safety import ROOT,guard


def saved_diagnostics(arm,root):
    stages=json.loads((root/'metrics.json').read_text())['stages']
    assert len(stages)==10
    outcomes=[]
    for t,r in enumerate(stages,1):
        for name in ('identity','translation','mean_only','full'):
            s=r['branch_readouts'][name]
            n=sum(map(sum,s['confusion']))
            h=sum(v[i] for i,v in enumerate(s['confusion']))
            assert math.isclose(s['all_seen'],h/n)
            no=sum(map(sum,s['confusion'][:-20]))
            stats=r.get('evaluator_only_transfer',{}).get(name)
            assert bool(stats)==(t in (2,5,10))
            raw=math.sqrt(stats['response_denominator']/no) if stats else None
            residual=raw*math.sqrt(stats['response_relative_error']) if stats else None
            outcomes.append(dict(arm=arm,stage=t,branch=name,samples=n,hits=h,old_n=no,
                        all_pct=100*h/n,raw_response_rms=raw,residual_rms=residual,
                        mean_error=stats['mean_error'] if stats else None,
                        relative_scatter_error=stats['scatter_relative_error'] if stats else None))
    return outcomes


def control(path):
    with path.open() as f:
        return {r['head']:r for r in csv.DictReader(f) if int(r['stage'])==10}


@torch.no_grad()
def endpoint(arm,folder,expected):
    source = origin('ir',0)
    os.environ.update(STUDY_ROOT=str(source),TORCH_HOME=str(source/'cache'))
    clock=json.loads((ROOT/'clock.json').read_text())
    clock['deadline']=min(clock['deadline'],float((ROOT/'endpoint_stop').read_text()))-100
    guard()
    p=build(clock)
    p.out=ROOT
    os.environ['STUDY_ROOT']=str(ROOT)
    cp=torch.load(source/'src/runs/rrs_shared/T1.pt',map_location='cpu',weights_only=False,mmap=True)
    assert cp['identity']==p.identity and cp['config']==p.cfg and p.cfg['seed']==0
    p.model.add_head(20)
    p.model.load_state_dict(cp['model'],strict=True)
    for k,a in p.model.adapters.items():
        a.merged=cp['merged_flags'][k]
        assert a.merged
    p.model.eval()
    del cp
    final=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False,mmap=True)
    state=final['state']
    assert state['phase']=='complete' and state['merges']==list(range(10))
    for t in range(2,11):
        payload=torch.load(folder/f'factors_{t:02}.pt',map_location='cpu',weights_only=True)
        install_factors(p.model,payload,t)
        if t<10:
            for a in p.model.adapters.values():
                a.merge()
    z,y=test_features(p,10)
    actual=state['stat_branches']['full']
    stored_means=state['oat_means']
    base=score(z,y,stored_means,actual,'ir',0,arm,10,'cuda',verify=False)
    for r in base:
        ref=expected[r['head']]
        errors={k:(r[k],ref[k]) for k in (*FIELDS,'new_within_hits') if r[k]!=int(ref[k])}
        if errors:
            raise ValueError((arm,'T10 reproduction',errors))
    print('verified archived predictions',arm,flush=True)
    # This is a stand-alone evaluator. The training process is no longer running.
    groups=[]
    for t in range(1,11):
        groups.append(train_features(p,t))
        guard()
        print('evaluator task',arm,t,round(time.time(),1),flush=True)
    # Only the compressed state is consumed. Both V0 versions return it second.
    _,fresh,_=oracle(p,groups)
    assert torch.equal(fresh['counts'],actual['counts']) and torch.equal(fresh['means'][-20:],stored_means[-20:])
    assert p.accesses==dict(train_loaded=24000,test_loaded=6000)
    for a in p.model.adapters.values():
        a.merge()
    max_error=0.
    for name,a in p.model.adapters.items():
        target=final['model'][f'backbone.blocks.{name}.attn.qkv.base.weight']
        max_error=max(max_error,float((a.base.weight.cpu()-target).abs().max()))
    assert max_error==0.
    mean_error=float((stored_means[:-20]-fresh['means'][:-20]).norm(dim=1).mean())
    scatter_error=float((actual['scatter']-fresh['scatter']).norm()/fresh['scatter'].norm())
    out=[]
    for m,mu in [('transported',stored_means),('fresh',fresh['means'])]:
        for c,v in [('transported',actual),('fresh',fresh)]:
            results=score(z,y,mu,v,'ir',0,arm,10,'cuda',verify=False)
            for result in results:
                out.append(dict(arm=arm,seed=0,stage=10,head=result['head'],center=m,scatter=c,
                    **{k:result[k] for k in (*FIELDS,'new_within_hits')},
                    all_pct=result['hits']/60,old_pct=100*result['old_hits']/result['old_n'],
                    new_pct=100*result['new_hits']/result['new_n'],
                    archived_mean_error=mean_error,archived_scatter_error=scatter_error,
                    qv_reload_max_abs=max_error))
    print('verified endpoint',arm,mean_error,scatter_error,max_error,flush=True)
    return out


def main():
    locks=exclusive()
    assert json.loads((ROOT/'decision.json').read_text())['seed0'] is not None
    assert (ROOT/'10.log').read_text().splitlines()[-1].startswith('complete ')
    setup()
    meta,results=[],[]
    for arm,folder,path in [('equal',Path(os.environ['PATH2']),ROOT/'table_2.csv'),
                             ('shared',ROOT/'10',ROOT/'10/prefix.csv')]:
        meta.extend(saved_diagnostics(arm,folder))
        results.extend(endpoint(arm,folder,control(path)))
        torch.cuda.empty_cache()
    export(ROOT/'ARCHIVE_DIAGNOSTICS.csv',meta)
    export(ROOT/'ENDPOINT.csv',results)
    print('complete',guard(),time.time())


if __name__=='__main__':
    main()
