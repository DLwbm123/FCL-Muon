"""Combine public RRS rows with completed per-stage receipts in lane directories."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

out = Path(__file__).resolve().parent
source = Path(sys.argv[1])
with (out.parent/'adamw_equal_spectrum_20261207/PER_STAGE.csv').open() as f:
    rows = [dict(r, basis='rrs', source='8037e9f', communication='') for r in csv.DictReader(f)]
lanes = sorted(source.glob('[0-7]'))
assert len(lanes) in (2,8)
for lane in lanes:
    for stage in range(1,11):
        r = json.loads((lane/f'stage{stage:02}.json').read_text())
        c = r['counts']
        assert c['hits']==c['new_hits']+c['old_hits'] and c['samples']==c['new_n']+c['old_n']
        assert c['old_hits']<=c['old_within_hits']<=c['old_n']
        assert stage==r['stage']
        d = r['steps']
        rows.append(dict(seed=r['seed'],stage=stage,basis=r['basis'],arm=r['arm'],source='paired replay',**c,
            task_net=r['task_net'],local_steps=r['local_steps'],all_pct=100*c['hits']/c['samples'],
            old_pct=100*c['old_hits']/c['old_n'] if stage>1 else '',new_pct=100*c['new_hits']/c['new_n'],
            old_within_pct=100*c['old_within_hits']/c['old_n'] if stage>1 else '',
            communication=json.dumps(r['communication'],sort_keys=True),
            matrix_steps=d['matrices'] if d else '',zero_matrix_steps=d['matrices']-d['positive'] if d else '',
            mean_active_rank=d['rank_sum']/d['positive'] if d and d['positive'] else '',
            mean_candidate_step=d['target_sum']/d['n'] if d else '',mean_written_step=d['actual_sum']/d['n'] if d else '',
            written_to_candidate_path_ratio=d['actual_sum']/d['target_sum'] if d and d['target_sum'] else '',
            max_abs_matrix_norm_error=d['max_abs'] if d else ''))
def save(name, records):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(records)
save('PER_STAGE.csv', rows)
summary=[]
deltas={}
lines=['# ImageNet-R 独立复核与基底交互','',
       '| 基底 | Seed | 普通 AdamW AIA % | 等谱 AIA % | 配对差 pp | T8–T10 旧类内部差 pp | T2–T10 新类差 pp |',
       '|---|---:|---:|---:|---:|---:|---:|']
for basis in sorted({r['basis'] for r in rows}, reverse=True):
    for seed in range(3):
        pair=[]
        for arm in ('adamw','equal'):
            stages=sorted((r for r in rows if int(r['seed'])==seed and r['basis']==basis and r['arm']==arm),key=lambda r:int(r['stage']))
            assert [int(r['stage']) for r in stages]==list(range(1,11))
            def avg(key, start):
                return mean(float(r[key]) for r in stages[start:])
            v=dict(basis=basis,seed=seed,arm=arm,AIA_T2_T10=avg('all_pct',1),AIA_T1_T10=avg('all_pct',0),
                   late_old_within_pct=avg('old_within_pct',7),new_T2_T10_pct=avg('new_pct',1),
                   T10_old_pct=float(stages[-1]['old_pct']),T10_new_pct=float(stages[-1]['new_pct']))
            pair.append(v)
            summary.append(v)
        a,b=pair
        gap=b['AIA_T2_T10']-a['AIA_T2_T10']
        deltas[basis,seed]=gap
        lines.append(f"| {basis.upper()} | {seed} | {a['AIA_T2_T10']:.3f} | {b['AIA_T2_T10']:.3f} | {gap:+.3f} | {b['late_old_within_pct']-a['late_old_within_pct']:+.3f} | {b['new_T2_T10_pct']-a['new_T2_T10_pct']:+.3f} |")
save('SUMMARY.csv',summary)
delta=deltas['rrs',2]
gate=json.loads((source/'gate.json').read_text())
assert abs(gate['delta_pp']-delta)<1e-9 and gate['advance']==(delta>0)
lines+=['',f"seed 2 的预设方向性门槛{'通过' if delta>0 else '未通过'}。RRS 三种子主指标平均配对差 {mean(deltas['rrs',s] for s in range(3)):+.3f} pp。主指标对 T2–T10 等权。旧类内部准确率限旧类候选，新类准确率使用全部已见类候选。"]
if ('pca',2) in deltas:
    interaction=[deltas['rrs',s]-deltas['pca',s] for s in range(3)]
    lines+=['','按 seed 0、1、2，RRS 相对当前任务 PCA 的增益差分别为 '+ '、'.join(f'{g:+.3f}' for g in interaction)+f' pp，平均 {mean(interaction):+.3f} pp。']
elif delta>0:
    lines+=['','PCA 配对实验待完成，基底交互待判定。']
else:
    lines+=['','按协议到此停止。']
lines+=['','[冻结协议](PROTOCOL.md) · [逐阶段计数及步长](PER_STAGE.csv) · [汇总](SUMMARY.csv)']
(out/'RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
