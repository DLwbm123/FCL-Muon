"""Build the public tables from the four endpoint receipts."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

out = Path(__file__).resolve().parent
root = Path(sys.argv[1])
arms = ('fedavg','shrink','gradient','spectral')
rows, solvers, contrasts = [], [], []
for seed in (0,1):
    for stage in (5,10):
        point = json.loads((root/str(seed)/f'endpoint{stage}.json').read_text())
        group = {r['arm']:r for r in point['rows']}
        assert tuple(group)==arms and all((r['seed'],r['stage'])==(seed,stage) for r in group.values())
        gradient,spectral = group['gradient'],group['spectral']
        rows.extend(group.values())
        solver = dict(seed=seed,stage=stage,**point['solver'])
        solvers.append(solver)
        contrast = dict(seed=seed,stage=stage)
        for k in ('old_within_hits','old_within_pct','old_hits','old_pct','new_hits','new_pct','all_pct','holdout_rms','fit_rms'):
            contrast[k] = spectral[k]-gradient[k]
        contrasts.append(contrast)
        assert all(abs(group[a]['step_norm']/solver['correction_norm']-1)<1e-5 for a in arms[1:])


def save(name,items):
    with (out/name).open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


save('PER_ENDPOINT.csv',rows)
save('SOLVER.csv',solvers)
save('SPECTRAL_MINUS_GRADIENT.csv',contrasts)
nwin = sum(c['old_within_hits']>0 for c in contrasts)
ntie = sum(c['old_within_hits']==0 for c in contrasts)
nloss = 4-nwin-ntie
avg = lambda key: mean(c[key] for c in contrasts)
report = ['# ImageNet-R 谱校正端点验证','',
    f"谱校正相对同幅普通梯度在旧类内部准确率上取得 {nwin} 胜、{ntie} 平、{nloss} 负，四端点等权平均 {avg('old_within_pct'):+.3f} pp。"
    f"同一批模型在全类别竞争下，旧类准确率差 {avg('old_pct'):+.3f} pp，新类 {avg('new_pct'):+.3f} pp，整体 {avg('all_pct'):+.3f} pp。",'',
    '## 谱校正减普通梯度','','旧类内部只允许在此前各任务的类别中预测。其余分类指标均允许所有已见类别参与竞争。命中差以样本为单位。','',
    '| Seed | 阶段 | 旧类内部命中差 | 旧类内部 pp | 全类别旧类 pp | 全类别新类 pp | 整体 pp | 验证类中心残差差 |',
    '|---:|---:|---:|---:|---:|---:|---:|---:|']
for c in contrasts:
    report.append('| {seed} | T{stage} | {old_within_hits:+d} | {old_within_pct:+.3f} | {old_pct:+.3f} | {new_pct:+.3f} | {all_pct:+.3f} | {holdout_rms:+.6f} |'.format(**c))
report += ['','## 各组绝对准确率','','四个端点分别计算百分比，再等权平均。','',
           '| 方法 | 旧类内部 % | 全类别旧类 % | 全类别新类 % | 所有样本 % |','|---|---:|---:|---:|---:|']
for arm in arms:
    group = [r for r in rows if r['arm']==arm]
    values = [mean(r[k] for r in group) for k in ('old_within_pct','old_pct','new_pct','all_pct')]
    report.append('| '+arm+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
if nwin == 4:
    verdict = '本次四个端点均支持谱方向相对普通梯度提升旧类内部判别。'
elif nwin == 0:
    verdict = '四个端点均未观察到谱方向相对同幅普通梯度增加旧类内部命中，不支持将其加入当前主方法。'
else:
    verdict = '两个种子的端点没有显示一致的旧类内部增益，本轮不足以支持将谱校正加入主方法。'
paired = {(r['seed'],r['stage'],r['arm']):r for r in rows}
vs_base = mean(r['old_within_pct']-paired[r['seed'],r['stage'],'fedavg']['old_within_pct']
               for r in rows if r['arm']=='spectral')
report += ['',verdict + f'相对未校正 FedAvg，谱校正的旧类内部准确率四端点平均变化 {vs_base:+.3f} pp。']
report += ['','## 范围与复核','',
    '每个端点均从未校正的既有轨迹恢复，分别按原顺序合并 FP32 因子。仅对当前 Q/V B 做一次端点干预。构造与独立验证分别使用任务内偶数类与奇数类。四组均重新前向并按相同数据拟合 OAT64 读出和 Full 的 rank64 散布。',
    '',f"非零三组的实际参数改变量均通过匹配检查，四个 FedAvg 端点复现存档的旧类内部、全类别旧类及新类命中数。"
    f"独立验证残差在 {sum(c['holdout_rms']<0 for c in contrasts)}/4 个端点低于同幅梯度。谱与普通梯度方向余弦范围 {min(r['gradient_cosine'] for r in solvers):.3f}–{max(r['gradient_cosine'] for r in solvers):.3f}。"
    f"近似求解的最终相对残差范围 {min(r['relative_solver_residual'] for r in solvers):.3f}–{max(r['relative_solver_residual'] for r in solvers):.3f}。",'',
    '同一 seed 下的 T5 与 T10 共享训练历史。结果仅评价此次固定划分、步长和阻尼下的离线端点干预。完整联邦训练轨迹的收益仍待验证。',
    '','[冻结协议](PROTOCOL.md) · [全部 16 行逐端点数据](PER_ENDPOINT.csv) · [四个配对差](SPECTRAL_MINUS_GRADIENT.csv) · [求解器诊断](SOLVER.csv)']
(out/'RESULTS_ZH.md').write_text('\n'.join(report)+'\n')
