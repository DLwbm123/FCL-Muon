"""Create the public report from completed per-stage receipts."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

out=Path(__file__).resolve().parent
root=Path(sys.argv[1])
rows,summary=[],[]
for seed in (0,1):
    for stage in range(1,11):
        receipt=json.loads((root/str(seed)/f'stage{stage:02}.json').read_text())
        assert (receipt['seed'],receipt['task'])==(seed,stage)
        for arm in ('adamw','equal'):
            c=receipt[arm]
            assert c['old_hits']+c['new_hits']==c['hits'] and c['old_n']+c['new_n']==c['samples']
            assert c['old_hits']<=c['old_within_hits']<=c['old_n']
            row=dict(seed=seed,stage=stage,arm=arm,**c,all_pct=100*c['hits']/c['samples'],
                new_pct=100*c['new_hits']/c['new_n'],old_pct=100*c['old_hits']/c['old_n'] if stage>1 else None,
                old_within_pct=100*c['old_within_hits']/c['old_n'] if stage>1 else None,
                task_net=receipt[arm+'_net'])
            d=receipt['diagnostic'] if arm=='equal' else None
            row.update(local_steps=d['n'] if d else None, matrix_steps=d['matrices'] if d else None,
                zero_matrix_steps=d['matrices']-d['positive'] if d else None,
                mean_active_rank=d['rank_sum']/d['positive'] if d else None,
                mean_candidate_step=d['target_sum']/d['n'] if d else None,
                mean_written_step=d['actual_sum']/d['n'] if d else None,
                written_to_candidate_path_ratio=d['actual_sum']/d['target_sum'] if d else None,
                max_abs_matrix_norm_error=d['max_abs'] if d else None)
            rows.append(row)
    for arm in ('adamw','equal'):
        group=[r for r in rows if (r['seed'],r['arm'])==(seed,arm)]
        summary.append(dict(seed=seed,arm=arm,AIA_T2_T10=mean(r['all_pct'] for r in group[1:]),
            AIA_T1_T10=mean(r['all_pct'] for r in group),**{k:group[-1][k] for k in
            ('hits','samples','old_hits','old_n','new_hits','new_n','old_within_hits','old_to_new','new_to_old')}))

def save(name,items):
    with (out/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(items)

save('PER_STAGE.csv',rows)
save('SUMMARY.csv',summary)
gaps=[summary[i+1]['AIA_T2_T10']-summary[i]['AIA_T2_T10'] for i in (0,2)]
lines=['# ImageNet-R 客户端 AdamW 单步等幅谱均衡','',
    f'主指标 T2–T10 AIA 的配对差（谱均衡减原 AdamW）在 seed 0、1 上分别为 {gaps[0]:+.3f}、{gaps[1]:+.3f} pp，两种子均值 {mean(gaps):+.3f} pp。','',
    '| Seed | 训练分支 | T2–T10 AIA % | 十阶段 AIA % | T10 旧类命中 | T10 新类命中 | T10 旧类内部命中 |',
    '|---|---|---:|---:|---:|---:|---:|']
for v in summary:
    lines.append('| {seed} | {arm} | {AIA_T2_T10:.3f} | {AIA_T1_T10:.3f} | {old_hits}/{old_n} | {new_hits}/{new_n} | {old_within_hits}/{old_n} |'.format(**v))
lines+=['','旧类内部命中以相同旧类图像评估，只在旧类间选标签。全类别旧类/新类命中均允许全部已见类别竞争。','',
        '| Seed | 新类命中胜/平/负阶段数 | 后三阶段旧类内部准确率平均差 pp | 后三阶段全类别旧类准确率平均差 pp | 最大单矩阵步长绝对误差 |',
        '|---|---:|---:|---:|---:|']
for seed in (0,1):
    a,b=([r for r in rows if r['seed']==seed and r['arm']==arm and r['stage']>1] for arm in ('adamw','equal'))
    delta=[y['new_hits']-x['new_hits'] for x,y in zip(a,b)]
    win=sum(i>0 for i in delta)
    tie=delta.count(0)
    late=lambda key:mean(y[key]-x[key] for x,y in zip(a[-3:],b[-3:]))
    lines.append(f"| {seed} | {win}/{tie}/{9-win-tie} | {late('old_within_pct'):+.3f} | {late('old_pct'):+.3f} | {max(x['max_abs_matrix_norm_error'] for x in b):.3g} |")
lines+=['', '两臂共用各自的 T1。原 AdamW 读出从既有特征缓存复核，逐阶段旧、新命中与已发布存档对齐。谱均衡使用本分支每步 AdamW 的状态和梯度，在每层 Q/V 上单独匹配权重步幅。两条路径可以在下一步出现梯度、方向和净位移差异。结果限于两个种子和冻结的等幅规则。',
        '', '[冻结协议](PROTOCOL.md) · [40 行逐阶段数据](PER_STAGE.csv) · [汇总表](SUMMARY.csv)']
(out/'RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
