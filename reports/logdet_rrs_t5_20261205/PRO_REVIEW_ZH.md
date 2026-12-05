# FCL-Muon 实验报告｜RRS 判别选基是否改善持续学习？

**供 Pro 评阅 · 2026 年 12 月 5 日**

**待决策的问题**　在固定历史暴露下，用新类标签选择更有判别力的 LoRA 子空间，是否值得成为 RRS 的主方法模块？现有证据支持保留原 RRS。ImageNet-R 的离线实验确认标签能改善冻结投影的判别力。实际训练到 T5 后，log-det 相对原 RRS 的 AIA 仅高 0.003 pp，终点少答对 16 张旧类图像、多答对 3 张新类图像。较简单的全局类均值加权以 +0.068 pp 取得最高 AIA，原 RRS 的 T5 总体和旧类准确率最高。训练比较限于一个种子，无法据此估计跨种子的效果。

## 1. 研究设定与已有正结果

联邦类增量学习中，每阶段引入新类别，客户端数据异质，训练时不回放旧类样本，测试时在全部已见类中分类。纯 RRS 在任务开始时利用当前与历史激活的 Gram 统计选出共享的低秩基 $A$。本地训练固定 $A$，用 AdamW 更新 LoRA 因子 $B_t$，服务器以 FedAvg 聚合。**Full** 指任务结束后的完整统计迁移。它用当前数据的适配前后特征拟合映射，将旧类均值和类内散布更新到新编码器的坐标，再与新类统计一起构建 LDA 分类器。此次三组都用相同的 Full 规则。仓库默认方案另含 selected route，这轮比较按冻结协议采用纯 RRS 作对照。

| 已完成的比较 | 数据与范围 | 原始 all-seen AIA 结果 |
|---|---|---|
| 纯 RRS + Full 对同一起点冻结的 rank64 LDA | ImageNet-R，T10，seed 0/1/2 | 三个配对差值为 +1.473、+1.199、+1.751 pp，均值 **+1.475 pp** |
| 同一 RRS 训练轨迹，Full 对仅迁移均值 | 同上 | **+0.447 ± 0.022 pp**（三种子均值 ± 样本标准差），增量主要来自旧类 |
| 同一个 T1 编码器冻结后比较分类器 | ImageNet-R，T10，seed 0 | FedRAN 81.561%，rank64 LDA 82.102%。继续适配并使用 Full 为 83.575% |
| 纯 RRS + Full 对解析基线 | CIFAR-100，T10，seed 0 | Full 93.560%，FedRAN v2 复现 92.314%，STSA-E 91.126%。持续适配用了更多训练计算，FedRAN 的平均遗忘更低 |

最有力的归因来自同轨迹读出对照，因为编码器完全共用。Full 对冻结 LDA 的比较同时包含持续适配与统计迁移的作用。ImageNet-R seed 1 终态复评中，简单平移分支有一张已错分图像的预测类别发生变化，准确率差为零，其余分支的混淆矩阵一致。

[ImageNet-R 三种子](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/imagenetr_rrs_seeds_20261128/RESULTS_ZH.md) · [同编码器 FedRAN/LDA](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/fedran_rrs_t1_20261128/RESULTS_ZH.md) · [CIFAR-100 解析基线](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/analytic_comparison_20261126/RESULTS_ZH.md)

## 2. 为什么测试全局类均值加权和 log-det

两个候选都从同一类 RRS 候选空间中选 32 个方向。记 $A_0$ 为当前编码器上的原 RRS 基，$H$ 为历史 Gram，$S$ 为当前 Gram。保持 $\mathrm{tr}(AHA^\top)$ 与 $A_0$ 匹配，并要求 $\mathrm{tr}(ASA^\top)$ 至少达到原值的 99%。前者控制旧激活在该子空间中的总能量，后者限制当前激活覆盖的损失。

- **全局类均值加权**在当前能量目标中加入归一化的类间散布项，偏向新类中心分得更开的方向。
- **log-det RRS**同时考虑类内散布 $W$ 和类间散布 $D$。从 $A_0$ 出发，在满足上述约束的候选中局部最大化下式。其动机是选择一组提供互补类间信息、且类内变异较小的方向。$D$ 与训练因子 $B_t$ 是不同的量。

$$
J(A)=\log\det\!\left[A(W+D+\epsilon I)A^\top\right]
-\log\det\!\left[A(W+\epsilon I)A^\top\right],
\qquad \epsilon=0.1\,\mathrm{tr}(W)/64+10^{-6}.
$$

**离线验证**使用已存的 ImageNet-R seed 0/1 编码器。T2–T5 各取第 2、6、11 层，合计 24 个配对单元。各组用相同支持集选基、相同新类测试图像做最近类均值分类，训练更新为零。24 个单元共享种子、任务与层，不能当作 24 次独立训练。

| 冻结投影选基 | 新类宏平均准确率 | 宏平均余弦 margin |
|---|---:|---:|
| 原 RRS | 42.73% | −0.03323 |
| 无标签、使用与全局加权相同的求解器 | 42.48% | −0.03937 |
| 全局类均值加权 | 45.91% | −0.00742 |
| log-det RRS | 45.99% | +0.00284 |

**标签效应确实存在。** 同求解器加回标签项提高 3.43 pp，24 个配对中 23 胜。全局加权对原 RRS 的净提升为 3.18 pp。**log-det 的额外收益主要出现在 margin 上。** 相对全局加权，margin 提高 0.01026，23/24 胜。准确率只提高 0.085 pp，12 胜、12 负，两个种子分别为 +0.352 和 −0.181 pp。两组共用 99% 覆盖下限，实际 log-det 接近 99.00%，全局加权为 99.08%–105.72%。

[无标签同求解器](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/label_only_rrs_control_20261205/RESULTS_ZH.md) · [log-det 离线对照](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/logdet_rrs_probe_20261205/RESULTS_ZH.md)

## 3. 训练验证与逐阶段结果

ImageNet-R，seed 0，Dirichlet α=0.05，10 个客户端，每阶段 20 类，每阶段 5 轮，每轮 5 个本地 epoch，batch 16。共享 $A$ 的秩为 32，Gram 和 Full 散布编码为 rank64。两种新方案只改变第 2、6、11 层的选基。对照复用已完成的原 RRS 存档，两个新组从同一 T1 检查点及随机数状态恢复，实训 T2–T5。三组的逐阶段测试样本和优化器步数一致。每个新组部署 12 次新基，历史暴露最大相对差为 $3.11\times10^{-9}$。该约束逐组对照各自当期编码器的原 RRS 基，后续编码器可随训练分化。

| 选基 | AIA@5 ↑ | T5 总体 ↑ | T5 旧类 ↑ | T5 新类 ↑ | T5 遗忘 ↓ |
|---|---:|---:|---:|---:|---:|
| 原 RRS | 88.137% | 83.419% | 82.226% | 88.226% | 6.189 pp |
| 全局类均值加权 | 88.205% | 83.323% | 81.986% | 88.710% | 6.539 pp |
| log-det RRS | 88.140% | 83.002% | 81.585% | 88.710% | 7.027 pp |

AIA@5 为五个阶段已见类准确率的等权均值。T5 旧类准确率按全部旧类样本统计。遗忘以各旧任务历史最佳准确率减去当前准确率，再对旧任务取均值。

**各阶段总体准确率，括号内为旧类 / 新类答对的图像数。** T1 只有新类。

| 阶段 | 原 RRS | 全局类均值加权 | log-det RRS |
|---|---:|---:|---:|
| T1 | 94.659%（0 / 514） | 94.659%（0 / 514） | 94.659%（0 / 514） |
| T2 | 89.515%（496 / 631） | 89.515%（497 / 630） | 89.436%（496 / 630） |
| T3 | 87.583%（1098 / 489） | 87.859%（1103 / 489） | 88.135%（1104 / 493） |
| T4 | 85.508%（1561 / 575） | 85.669%（1562 / 578） | 85.468%（1559 / 576） |
| T5 | 83.419%（2054 / 547） | 83.323%（2048 / 550） | 83.002%（2038 / 550） |

T3 时 log-det 比原 RRS 多答对 6 张旧类、4 张新类，总体领先 0.552 pp。到 T5，旧类有 2,498 张，新类有 620 张。两种新方案都比原 RRS 多答对 3 张新类，全局加权少答对 6 张旧类，log-det 少答对 16 张旧类。log-det 的五阶段平均打平，包含了中期领先和末期落后。单看 T5 或单看 AIA 都会漏掉其中一部分。

[训练协议](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/logdet_rrs_t5_20261205/PROTOCOL.md) · [正式结果](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/logdet_rrs_t5_20261205/RESULTS_ZH.md) · [逐阶段数据](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/logdet_rrs_t5_20261205/PER_STAGE.csv) · [逐任务数据](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/logdet_rrs_t5_20261205/PER_TASK.csv)

## 4. 之前的谱实验如何约束解释

| 已检验的机制 | 关键观察 | 尚未解决的问题 |
|---|---|---|
| 服务端谱均衡 SSB | 匹配 Frobenius 范数的 $p=0.5$ 方案，三种子 Full AIA@5 差 −0.140 pp，描述性 95% 配对区间 [−0.340, +0.059]。第二轮 S2 对 FedAvg 的新类、旧类加权 AIA 贡献分别为 +0.373、−0.376 pp，总差 −0.004 pp | S2 对自身范数对照 S3 高 0.503 pp，说明更新尺度影响比较。共识组 S4/S5 没有有效 T5，不能据此否定所有谱均衡机制 |
| 以旧类真实统计作 oracle 读出 | 同编码 rank64 下，FedAvg 十阶段 oracle−Full AIA 分别为 +0.809、+0.517 pp，两种子均值 +0.663 pp。seed 0 上，S2 相对 FedAvg 的 oracle AIA@5 高 0.429 pp，T5 单阶段只高 0.032 pp | oracle 用旧训练样本在新编码器下重算统计，实际部署无此权限。G0 两种子仍待判定。加权迁移 OAT 本身未跑；这些数值也没有直接测量 log-det 轨迹的 oracle |
| 用 Full 残差预测旧类误差 | 两种子、192 个等范数小扰动。同层内旧类 logit 残差的排序相关由 0.9087 升至 0.9256，24 组中 9 胜、8 平、7 负 | 原始漂移已有较强预测力，尚未证明用残差选方向能改善实际训练 |
| 按客户端校正类均值对比 | α=0.05 下，至少一张样本口径的共现图在 20 个阶段均连通。T2–T5 严格口径下，每阶段有跨客户端重复支持的强类对仅 2–15 个。客户端校正的冻结投影准确率比全局加权低 0.35 pp | 结构可识别不保证估计精度。缺少支持它优于全局加权的证据 |

[SSB 第一轮](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/server_ssb_20261129/RESULTS_ZH.md) · [SSB 第二轮](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/server_ssb_followup_20261130/RESULTS_ZH.md) · [oracle 四格对照](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/oat_backfill_20261201/RESULTS_ZH.md) · [Full 残差](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/full_residual_probe_20261205/RESULTS_ZH.md) · [客户端校正](https://github.com/DLwbm123/FCL-Muon/blob/b44b6c749a3dfec53e8c1c6f9a2f55c6e7a7c080/reports/class_contrast_probe_20261205/RESULTS_ZH.md)

## 5. 请 Pro 独立判断

目前可确认两件事。第一，类标签为冻结投影提供了真实判别信息。第二，到 T5 为止，用该信息换基没有给实际任务带来可辨认的 AIA 优势。两次评测之间改变了读出层级、训练过程和预测类别范围。离线评测只区分当期新类，部署时还要在所有已见类之间竞争。现有结果没有定位哪一项造成了脱节。

1. **是否已有充分理由停止判别选基这条路线？** 请区分全局标签项与 log-det 相对全局加权的额外效应。若认为单 seed T5 仍值得复核，请指出希望复核哪一个具体效应，以及多大差距才足以改变保留原 RRS 的决策。
2. **哪个现有数据分析最能区分两种解释？** 一种是训练后的表示确实损伤旧类，另一种是表示仍有用，但跨任务分数竞争或统计迁移抹掉了收益。已有三组逐任务结果、检查点或逐阶段 LoRA 因子，以及原 RRS 的 Full/oracle 对照。请指出首选对照、所需数据，以及哪两种结果会导向不同决策。
3. **历史暴露约束控制了多少实际遗忘？** 对旧激活二阶矩 $H$，单层线性更新 $B_tA$ 的输出扰动能量为 $\mathrm{tr}(B_t A H A^\top B_t^\top)$。现有协议匹配 $\mathrm{tr}(AHA^\top)$，训练后的 $B_t$ 可能给不同方向不同权重。这是可检验的解释，尚无实测归因。请判断测量它能否解释超出当前证据的内容，以及应如何排除它仅与旧类错误相关。
4. **论文主张应落在哪里？** 对照三种子的 Full 迁移收益、两轮 SSB 和此次判别选基，请指出目前数据最能支撑的一条方法主张、最薄弱的因果环节，以及一个足以证伪该环节的对照。优先使用已有存档。
