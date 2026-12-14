"""Turn only audited public aggregates into public stage, cost, and round records."""
import csv
import json
import math
from pathlib import Path
import sys

from analyze import emit,read,analyze


def unpack(root,out):
    hist=Path(__file__).resolve().parents[1]
    source=read(hist/'rrs_spectrum_replication_20261207'/'PER_STAGE.csv')
    control={(int(r['seed']),int(r['stage'])):r for r in source if r['basis']=='rrs' and r['arm']=='equal'}
    old=read(hist/'spectral_readout_20261212'/'PER_STAGE.csv')
    within={(int(r['seed']),int(r['stage'])):r for r in old
            if r['dataset']=='ir' and r['head']=='lda' and r['arm']=='equal'}
    assert len(control)==len(within)==30
    rounds,blocks,costs,rows,flows,cohorts=[],[],[],[],[],[]
    for seed in range(3):
        path=root/str(seed)
        loaded=read(root/f'scores_{seed}.csv')
        assert len(loaded)==20
        mapped={(int(r['stage']),r['arm']):r for r in loaded}
        rows.extend(loaded)
        flows.extend(read(root/f'flows_{seed}.csv'))
        cohorts.extend(read(root/f'cohorts_{seed}.csv'))
        for t in range(1,11):
            base=control[seed,t]
            for k in ('samples','old_n','new_n','hits','old_hits','new_hits','old_within_hits','old_to_new','new_to_old'):
                assert int(base[k])==int(mapped[t,'F'][k])==int(within[seed,t][k])
            assert mapped[t,'F']['new_within_hits']==within[seed,t]['new_within_hits']
            if t==1:
                continue
            trial=json.loads((path/f'stage{t:02}.json').read_text())
            assert (trial['seed'],trial['stage'],trial['reloaded'])==(seed,t,True)
            assert all(int(mapped[t,'W'][k])==v for k,v in trial['counts'].items())
            comm=trial['communication']
            assert comm['RRS_compressed_upload']==t*(12*10*(44+768*65*4))
            if base['communication']:
                assert json.loads(base['communication'])==comm
            w=trial['steps']
            assert int(base['local_steps'])==trial['optimizer_steps']==w['n']
            assert w['matrices']==w['n']*24==int(base['matrix_steps'])
            assert w['max_abs']<1e-5 and abs(w['actual_sum']/w['target_sum']-1)<1e-5
            costs.append(dict(seed=seed,stage=t,reloaded=int(trial['reloaded']),
                              visits=trial['samples_seen'],steps=w['n'],matrices=w['matrices'],
                              active=w['positive'],mean_rank=w['rank_sum']/w['positive'],
                              max_error=w['max_abs'],written_ratio=w['actual_sum']/w['target_sum'],
                              net_W=trial['net'],net_F=float(base['task_net']),
                              peak_bytes=trial['peak_bytes'],rrs_bytes_to_date=comm['RRS_compressed_upload'],
                              subtotal_bytes_to_date=sum(comm.values())))
            for j in range(1,6):
                data=json.loads((path/f'round{t:02}_{j}.json').read_text())
                r=data['summary']
                assert (r['seed'],r['stage'],r['round'])==(seed,t,j)
                assert r['n']*25==trial['samples_seen']
                assert r['max_residual']<=1e-6 and r['max_identity_error']<=1e-6
                assert r['loss_W']<=r['loss_F']*(1+1e-6)
                assert [b['block'] for b in data['blocks']]==list(range(24))
                assert all(math.isfinite(v) for v in r.values())
                for k in ('loss_F','loss_W','current_F','current_W','history_F','history_W'):
                    assert math.isclose(sum(b[k] for b in data['blocks']),r[k],rel_tol=1e-9)
                rounds.append(r)
                for b in data['blocks']:
                    blocks.append(dict(seed=seed,stage=t,round=j,**b))
    assert [len(x) for x in (rounds,blocks,costs,rows,flows,cohorts)]==[135,3240,27,60,60,330]
    for key,table in [('ROUNDS',rounds),('BLOCKS',blocks),('COSTS',costs),
                      ('PER_STAGE',rows),('FLOWS',flows),('COHORTS',cohorts)]:
        emit(out/(key+'.csv'),table)
    analyze(out,out)


if __name__=='__main__':
    unpack(Path(sys.argv[1]),Path(sys.argv[2]))
