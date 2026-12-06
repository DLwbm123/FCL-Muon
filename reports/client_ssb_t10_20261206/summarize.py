"""Summarize the two paired runs after T10. Argument: root of downloaded receipts."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

out = Path(__file__).resolve().parent
receipts = Path(sys.argv[1])
keys = ('samples','hits','old_n','old_hits','new_n','new_hits')
with (out.parent/'transport_width_20261206/PER_STAGE.csv').open() as stream:
    reference = {(int(r['seed']),int(r['task'])):{k:int(r[k]) for k in keys}
                 for r in csv.DictReader(stream) if r['arm']=='oat64'}
rows,summary = [],[]
for seed in (0,1):
    groups = {arm:[] for arm in ('adamw','ssb')}
    for t in range(1,11):
        receipt = json.loads((receipts/str(seed)/f'stage{max(2,t):02}.json').read_text())
        assert (receipt['seed'],receipt['task'])==(seed,max(2,t))
        base=reference[seed,t]
        for arm,history in groups.items():
            c = base if arm=='adamw' or t==1 else receipt['counts']
            assert c['hits']==c['old_hits']+c['new_hits'] and c['samples']==c['old_n']+c['new_n']
            assert all(c[k]==base[k] for k in ('samples','old_n','new_n'))
            pct = 100*c['hits']/c['samples']
            history.append(pct)
            net = receipt['t1_net'] if t==1 else receipt[arm+'_net']
            measured = t>1 and arm=='ssb'
            local = receipt['local']
            rows.append(dict(seed=seed,task=t,arm=arm,**c,all_pct=pct,
                   old_pct=100*c['old_hits']/c['old_n'] if c['old_n'] else None,
                   new_pct=100*c['new_hits']/c['new_n'],running_AIA=mean(history),
                   task_net_weight_step=net,local_steps=local['n'] if measured else None,
                   mean_local_weight_step=local['total']/local['n'] if measured else None,
                   rms_local_weight_step=math.sqrt(local['squares']/local['n']) if measured else None,
                   max_local_weight_step=local['maximum'] if measured else None))
            if t==10:
                summary.append(dict(seed=seed,arm=arm,AIA_T2_T10=mean(history[1:]),
                                    AIA_T1_T10=mean(history),**c))
assert len(rows)==40 and len(summary)==4

def save(file,items):
    with (out/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(items)

save('PER_STAGE.csv',rows)
save('SUMMARY.csv',summary)
r=['# ImageNet-R 客户端逐步 SSB 对照','',
   '两个种子均从与对照相同的 T1 开始，T2 起客户端采用原始 NS5 更新。AdamW 直接复用存档。两组读出均为 OAT64 均值递推和 Full rank64 散布。', '',
   '| Seed | 更新规则 | T2–T10 AIA % | 十阶段 AIA % | T10 旧类命中 | T10 新类命中 |','|---|---|---:|---:|---:|---:|']
for s in summary:
    r.append('| {seed} | {arm} | {AIA_T2_T10:.3f} | {AIA_T1_T10:.3f} | {old_hits}/{old_n} | {new_hits}/{new_n} |'.format(**s))
changes = []
for seed in (0,1):
    a,b=[s for s in summary if s['seed']==seed]
    changes.append(b['AIA_T2_T10']-a['AIA_T2_T10'])
r += ['',f'主指标按种子配对，SSB 减 AdamW 在 seed 0、1 上分别为 {changes[0]:+.3f}、{changes[1]:+.3f} pp，两种子均值 {mean(changes):+.3f} pp。',
      '', '## 实际权重步长','',
      '| Seed | T2–T10 本地 SSB 步数 | 本地步长均值 | 各任务净步长均值 SSB | 各任务净步长均值 AdamW |','|---|---:|---:|---:|---:|']
for seed in (0,1):
    b=[x for x in rows if x['seed']==seed and x['task']>1 and x['arm']=='ssb']
    a=[x for x in rows if x['seed']==seed and x['task']>1 and x['arm']=='adamw']
    n=sum(x['local_steps'] for x in b)
    m=sum(x['local_steps']*x['mean_local_weight_step'] for x in b)/n
    r.append(f"| {seed} | {n} | {m:.6f} | {mean(x['task_net_weight_step'] for x in b):.6f} | {mean(x['task_net_weight_step'] for x in a):.6f} |")
r+=['','步长均为各层 Q/V 的联合 Frobenius 范数。每个本地 SSB 步按 FP32 实际参数差及所用 A 的 Gram 计算。任务净步长由合并前因子直接计算。AdamW 存档只支持恢复任务净步长。两种更新规则使用相同标称学习率，实际步幅和方向都可能变化。','',
    '[冻结协议](PROTOCOL.md) · [40 行逐阶段数据和步长](PER_STAGE.csv) · [汇总表](SUMMARY.csv)']
(out/'RESULTS_ZH.md').write_text('\n'.join(r)+'\n')
