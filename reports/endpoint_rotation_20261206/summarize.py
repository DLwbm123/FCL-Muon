"""Build public tables from the per-seed aggregate receipts; no features exported."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

dest=Path(__file__).resolve().parent
root=Path(sys.argv[1])
arms=("fedavg","guided","random")
labels={"fedavg":"FedAvg","guided":"定向","random":"随机"}
metrics=("all_pct","old_pct","new_pct","old_within_pct","center_md")
endpoints=[]
layers=[]
gates=[]


def save(name,rows):
    if not rows:
        return
    with (dest/name).open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


for s in (0,1):
    for t in (3,5,10):
        p=root/str(s)
        rec=json.loads((p/f"endpoint{t}.json").read_text())
        ls=json.loads((p/f"layers{t}.json").read_text())
        assert len(ls)==12 and (rec["seed"],rec["stage"])==(s,t)
        gain=rec["energy_reduction"]
        ready=gain>=.01
        es=rec["rows"]
        assert {(r['arm'],r['readout']) for r in es}==({(a,h) for a in arms for h in ('Full','OAT64')} if ready else set())
        mismatch=max(abs(r['guided_'+k]-r['random_'+k]) for r in ls for k in ('q','v'))
        gates.append(dict(seed=s,stage=t,accepted=ready,guided_reduction_pct=100*gain,
            random_reduction_pct=100*(1-sum(r['random_energy'] for r in ls)/sum(r['base'] for r in ls)),
            active_layers=sum(r['angle']>0 for r in ls),
            max_qv_match_error=mismatch,max_guided_q=max(r['guided_q'] for r in ls),
            max_guided_v=max(r['guided_v'] for r in ls),
            max_spectrum_error=max(r[a+'_spectrum_error'] for r in ls for a in ('guided','random'))))
        endpoints.extend(es)
        layers.extend(ls)
save("SPACE.csv",gates)
save("PER_LAYER.csv",layers)
save("PER_ENDPOINT.csv",endpoints)
lines=["# ImageNet-R A0 任务末等谱旋转端点实验","",
       "seed 0、1 的 T3、T5、T10 均从各自原 FedAvg 任务起点和同一组已训练因子出发。全程零优化器更新。每个种子固定一张卡，同时最多两张。","",
       "## 真实因子的旋转空间","",
       "| Seed | 阶段 | 有旋转的层 | 定向历史能量降幅 | 随机历史能量降幅 | 最大 Q / V 响应 RMS 改变量 | 进入前向比较 |",
       "|---:|---:|---:|---:|---:|---:|---|"]
for g in gates:
    lines.append(f"| {g['seed']} | T{g['stage']} | {g['active_layers']}/12 | {g['guided_reduction_pct']:.3f}% | {g['random_reduction_pct']:.3f}% | {100*g['max_guided_q']:.2f}% / {100*g['max_guided_v']:.2f}% | {'是' if g['accepted'] else '否'} |")
lines+=["",f"部署 FP32 后，同一层同一分支的随机对照与定向组的 RMS 改变量最大绝对差为 {max(g['max_qv_match_error'] for g in gates):.2g}（相对原更新 RMS 的比例）。最大逐奇异值误差除以该分支最大奇异值为 {max(g['max_spectrum_error'] for g in gates):.2g}。历史与当前响应均基于任务前 patch Gram。","",
"## 配对端点结果","",
"表中准确率为百分比。旧类准确率以所有已见类为候选，旧内准确率仅以旧类为候选。旧→新和新→旧分别是两组之间的误判图像数。每个端点三组共享测试样本。","",
"| Seed | 端点 | 读出 | 更新 | 全部 | 旧类 | 新类 | 旧内 | 旧→新 / 旧样本 | 新→旧 / 新样本 |",
"|---:|---:|---|---|---:|---:|---:|---:|---:|---:|"]
for r in endpoints:
    lines.append(f"| {r['seed']} | T{r['stage']} | {r['readout']} | {labels[r['arm']]} | {r['all_pct']:.3f} | {r['old_pct']:.3f} | {r['new_pct']:.3f} | {r['old_within_pct']:.3f} | {r['old_to_new']} / {r['old_n']} | {r['new_to_old']} / {r['new_n']} |")
if endpoints:
    findings=[]
    rows={(r['seed'],r['stage'],r['readout'],r['arm']):r for r in endpoints}
    lines+=["","## 定向旋转相对两项对照","","先在同一 seed、同一端点、同一读出内作差，再对通过门槛的端点等权。准确率差单位为百分点，中心误差差为原 Mahalanobis 单位，负值表示中心误差下降。胜/平/负据总体正确数。","","| 读出 | 定向相对 | Δ全部 | Δ旧类 | Δ新类 | Δ旧内 | Δ中心误差 | 胜/平/负 |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for head in ("Full","OAT64"):
        for other in ("fedavg","random"):
            pairs=[(r,rows[s,t,h,other]) for (s,t,h,a),r in rows.items() if h==head and a=="guided"]
            ds=[mean(r[k]-v[k] for r,v in pairs) for k in metrics]
            wins=[r['all_pct']-v['all_pct'] for r,v in pairs]
            record='/'.join(str(sum(f(x) for x in wins)) for f in (lambda x:x>0,lambda x:x==0,lambda x:x<0))
            lines.append(f"| {head} | {labels[other]} | "+' | '.join(f'{x:+.4f}' for x in ds)+f' | {record} |')
lines+=["","## 实施与证据范围","",
"定向组对每层任务累计 B 使用共用右正交旋转，随机对照只用当前 Gram 和两项实际响应改变量匹配，每层每端点一个固定随机实现。当前任务训练图像在端点上重新前向，以所得统计重新拟合 Full 和 OAT64。每一端点的 OAT64 均从自己原 A0 前缀上的 OAT64 均值递推，邻近权重沿用任务开始时的原 Full 头，散布采用本端点 Full 的估计。两种 FedAvg 读出的新旧正确数逐端点核对存档。旧训练样本仅用于测量端点真实中心，所有臂的中心误差使用同一原轨迹 oracle 协方差度量。",
"","只评价单次任务末干预。这些读数覆盖两个种子与指定端点，不能拼成一条连续训练轨迹的 AIA。随机对照只匹配每层 Q/V 当前响应 RMS，未控制全网所有最终预测变化。","",
"[冻结协议](PROTOCOL.md) · [逐端点结果](PER_ENDPOINT.csv) · [旋转空间](SPACE.csv) · [逐层谱与匹配误差](PER_LAYER.csv)"]
(dest/"RESULTS_ZH.md").write_text('\n'.join(lines)+'\n')
