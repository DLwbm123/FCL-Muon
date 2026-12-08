"""Build public tables from the completed four-lane run directory."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

source = Path(sys.argv[1])
out = Path(__file__).resolve().parent


def save(name, rows):
    with (out/name).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def percentage(row, numerator, denominator):
    return 100*row[numerator]/row[denominator] if row[denominator] else None


def matches(arms):
    target = arms[-1]['new']
    points = []
    for i, (a,b) in enumerate(zip(arms[:2],arms[1:3])):
        low, high = sorted((a['new'],b['new']))
        if not low <= target <= high:
            continue
        if low==high:
            points.extend((r['arm'],r['old']) for r in (a,b))
        else:
            ratio = (target-a['new'])/(b['new']-a['new'])
            old = a['old'] + ratio*(b['old']-a['old'])
            points.append((a['arm']+' / '+b['arm'], old))
    return points


def main():
    stages, matrices, summary, rounds = [], [], [], []
    for i, arm in enumerate(('half','three_quarters','adamw','equal')):
        lane = source/str(i)
        group = []
        for t in range(1,11):
            r=json.loads((lane/f'stage{t:02}.json').read_text())
            assert (r['stage'],r['arm'])==(t,arm)
            assert r['hits']==r['old_hits']+r['new_hits']
            r.update(all_seen=percentage(r,'hits','samples'),old=percentage(r,'old_hits','old_n'),
                     new=percentage(r,'new_hits','new_n'),old_within=percentage(r,'old_within_hits','old_n'))
            stages.append(r)
            if t==1:
                continue
            group.append(r)
            for rnd in range(1,6):
                rows=json.loads((lane/f'round{t:02}_{rnd}.json').read_text())
                assert len({(v['layer'],v['projection']) for v in rows})==len(rows)==24
                for metric in ('history','weight'):
                    sums={k:sum(v[metric][k] for v in rows) for k in ('own','cross','net')}
                    rounds.append(dict(arm=arm,stage=t,round=rnd,metric=metric,**sums,
                                       cross_over_own=sums['cross']/sums['own'] if sums['own'] else None))
                    for v in rows:
                        matrices.append(dict(arm=arm,stage=t,round=rnd,layer=v['layer'],projection=v['projection'],
                                             metric=metric,**v[metric]))
        summary.append(dict(arm=arm,**{k:mean(r[k] for r in group) for k in ('all_seen','old','new','old_within')}))
    save('PER_STAGE.csv',stages)
    save('PER_ROUND.csv',rounds)
    save('PER_MATRIX.csv',matrices)
    save('SUMMARY.csv',summary)
    lines=['# ImageNet-R seed 2 新类学习匹配与聚合诊断','',
           '| 更新 | T2–T10 AIA % | 旧类 % | 新类 % | 旧类内部 % |','|---|---:|---:|---:|---:|']
    for row in summary:
        lines.append('| {arm} | {all_seen:.3f} | {old:.3f} | {new:.3f} | {old_within:.3f} |'.format(**row))
    lines.append('')
    matched=matches(summary)
    if matched:
        for label, baseline in matched:
            lines.append(f"在等谱新类准确率 {summary[-1]['new']:.3f}% 处，AdamW 区间 {label} 的匹配旧类准确率为 {baseline:.3f}%，等谱减对照为 {summary[-1]['old']-baseline:+.3f} pp。中间值使用预设线性插值。")
    else:
        lines.append('三个预设学习率的相邻实测区间均未覆盖等谱的新类准确率。匹配差值不可估计。')
    lines+=['','| 更新 | 历史自身项之和 | 历史交叉项之和 | 交叉项 / 自身项 | 聚合项之和 |','|---|---:|---:|---:|---:|']
    for row in summary:
        g=[v for v in rounds if v['arm']==row['arm'] and v['metric']=='history']
        own,cross,net=(sum(v[k] for v in g) for k in ('own','cross','net'))
        lines.append(f"| {row['arm']} | {own:.5g} | {cross:.5g} | {cross/own:.4f} | {net:.5g} |")
    lines+=['','以上原值使用各轨迹各阶段的历史 Gram，随样本数和激活规模变化。逐轮文件另列实际权重空间相同分解。跨轨迹差异只能作描述性解释。','',
            '[协议](PROTOCOL.md) · [阶段](PER_STAGE.csv) · [汇总](SUMMARY.csv) · [轮次](PER_ROUND.csv) · [逐矩阵](PER_MATRIX.csv)']
    (out/'RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
