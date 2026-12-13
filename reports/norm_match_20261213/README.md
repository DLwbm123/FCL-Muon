# 首轮聚合的方向和范数对照

[实验结果](RESULTS_ZH.md) · [预先冻结的协议](PROTOCOL_ZH.md) · [逐客户端观测](CLIENTS.csv) · [六起点对比](CONTRASTS.csv) · [判定表](EFFECTS.csv)

## 复算

在本目录用 Python 3.10 或更高版本运行下列命令。第一条只用标准库，输入为公开的 CLIENTS、CHECK、END 三张表。第二条需要 Matplotlib，仅用于重新绘制静态图。

```bash
python3 summarize.py
python3 plot.py
```

- [design.py](design.py) 包含运行前锁定的四格构造、联合范数校验和对称分解。[summarize.py](summarize.py) 校验数据覆盖、逐客户样本流向、范数和参考值，再生成下表。原始分片使用 `python3 summarize.py --raw DIRECTORY` 导入，也支持用 `--output DIRECTORY` 指定输出位置。
- [evaluate.py](evaluate.py) 只加载已保存的客户端端点。重新前向还需要此前的只读运行目录、数据与环境。沿用[前一轮](../aggregation_20261213/README.md)和[原始起点复原](../one_round_20261213/README.md)的环境变量，额外将 `ENDPOINTS` 指向上一轮保留了 `main.py`、每个起点的 `part_*.pt`、`clients_*.csv` 和 `check_*.csv` 的目录，将 `ROUND_ARCHIVE` 指向原始起点复原代码。把本目录的代码放入空的独立运行目录后用 `bash start.sh` 执行。只允许运行在指定设备。无缺档训练路径。公开表格可以复算统计结果，重建模型还需未公开的端点和输入。
- 每个起点从原档案的 T1 与之前各期因子复原历史权重和分类统计。四种干预共用起点、头和十个本地更新。候选在前向 V 和官方测试图像之前锁定。评估后丢弃副本，按原存档进入下一阶段，任何候选的输出均不影响下一起点。当前任务原始存档的 B 只用于复原后续历史及末端核对。
- 头用上一阶段 OAT64 中心、Full 的 rank64 散布和当前拟合集的起点特征中心构建。T2 的上一阶段直接取 T1。V 的图像来自本轮未参与拟合、本地更新或选弱的验证子集。旧类保持则在所有先前阶段的官方测试图像上计算。各组均在全部已见类之间判别。V 与官方测试计数不相加。

## 四格命名

本目录的“官方测试”沿用项目用语，指[上游 FCIL 所用 YAML 固定划分](../../fcl/data.py)的 6,000 张测试图像。其余 24,000 张用于训练侧划分。阶段评估只取其中已见类别。跨种子图像复用，早期的测试图像也会在后期再次出现。

| arm | 增量方向 | 联合范数 |
| --- | --- | --- |
| start | 本轮零更新 | 0 |
| F_low | FedAvg | FedAvg 原范数 |
| W_low | 普通加权回归 | FedAvg 原范数 |
| F_high | FedAvg | 回归原范数 |
| W_high | 普通加权回归 | 回归原范数 |

对每个块，令 $D_k$ 是客户端 $k$ 的真实增量，$p_k$ 是样本权重，$C_k$ 是共享基内的每个 patch 输入二阶矩。原加权回归求解 $\min_W\sum_k p_k\lVert (W-D_k)C_k^{1/2}\rVert_F^2$。设 $F=\sum_k p_kD_k$，实际使用[上一轮求解器](../aggregation_20261213/compare.py)的解

$$
W=F+\left[\sum_k p_k(D_k-F)C_k\right]\left(\sum_k p_k C_k\right)^\dagger .
$$

所有块合为同一向量。原始 FP32 部署值提升至 FP64 后算比例 $s=\lVert W\rVert_F/\lVert F\rVert_F$，两项干预分别为 $W/s$ 与 $sF$，再回写 FP32。缩放不改变各自的层间配比。这里的步长仅指聚合增量的绝对范数。客户端学习率、优化器及本地路径完全共用。

## 表格

| 表 | 内容 |
| --- | --- |
| [CLIENTS.csv](CLIENTS.csv) | 每行一个 seed、stage、slot、arm 的组合。60 个位置，每处 5 个状态。slot 为模拟客户编号，历史测试按同号槽位合并，不假设跨任务是真实的同一个人 |
| [CLIENT_PAIRS.csv](CLIENT_PAIRS.csv) | 在同一个位置直接横向比较五组的 V 命中率、V 降损、官方旧类和当前新类命中率。n 为对应观察数。小客户结果波动较大，不能把各位置的准确率简单平均来复算主表 |
| [CHECK.csv](CHECK.csv) | 每起点每状态的更新范数、实际合并增量范数、方向余弦、重建和数值误差。peak_bytes 为进程当时累计的 PyTorch 分配峰值，非整卡占用 |
| [END.csv](END.csv) | 原轨迹末端 QKV、历史、中心、散布误差及图像读取计数。train_loaded 包含复原历史、计算支持统计、前向验证等读取，train_steps 为本次新训练步数 |
| [BY_POINT.csv](BY_POINT.csv) | 各个起点的分类、保留、损失、配对变化和命中计数 |
| [SUMMARY.csv](SUMMARY.csv) | scope 为全部六个起点、单种子或单阶段。sum_ 开头的列是观察次数总和。其余指标为起点等权均值 |
| [CONTRASTS.csv](CONTRASTS.csv) | 每起点每个指标的五个状态及其简单效应、对称分解和交互 |
| [EFFECTS.csv](EFFECTS.csv) | 六起点效应均值及正负次数。positive 和 negative 按原指标的算术符号统计。better 标记越高或越低越好，supported 对有利方向应用冻结判据 |
| [WORST.csv](WORST.csv) | V 上最低、次低降损的槽位和样本数，以及 Q 上预先定位的固定客户在 V 上的降损。起点状态的降损都为 0，同值按槽位排序 |
| [GEOMETRY.csv](GEOMETRY.csv) | 以原 FedAvg 向量长度为单位，分解两种回归更新平行和垂直于 FedAvg 的分量，仅解释参数几何，不参与判定 |

## 口径和字段

- panel 为 all 时保留全部客户。V10 是敏感性分析，每起点只保留 V 至少 10 张的位置，重新归一化权重并在保留集合内重新选定 Q 上的最低者。此表的官方测试项留空。所有结果均由同一批候选算出。
- fit、query 为支持集中两个互斥子集的张数。weight 按两者之和归一化。q_gain 是原 FedAvg 在 Q 上的竞争降损。tracked 标记主分析每起点 q_gain 最低者。Q 参与了本地学习。V 上按 weight 汇总降损，按对应样本总数汇总命中率。
- v、old、new 前缀分别为新类验证、旧类官方测试、当前新类官方测试。n、hits、within、cross、stolen 分别为观察数、全类别命中、组内命中、跨组误判、组内正确却被另一组抢走。最后一项恒等于 within 减 hits。跨组误判中还有组内本来就判错的样本。loss 是正确类别与另一组全部类别竞争的平均负对数概率，R 为起点 loss 减当次 loss。
- start_lost、start_gained、kept 是相对起点的对变错、错变对、两次都对的数量。fed_lost、fed_gained 以原 FedAvg 为参照。learned 是在 V 上起点判错而本地端点判对的次数。missing 是其中原 FedAvg 判错的次数。rescued 指候选将 missing 中的错误纠正，extra_lost 指原 FedAvg 保住而候选丢失的本地新增命中。learned_kept 等于 learned 减 missing 加 rescued 再减 extra_lost。
- acc、pct、retention、all_seen、balanced 用百分数，vs_start 与 vs_fed 用百分点。old_retention 为旧类起点命中中仍正确的比例。all_seen 按官方旧类和当前新类图像数合并，balanced 给新旧两组各一半权重。v_min_R 取各客户 R 的最小值，v_bottom2_R 取最小两人的均值，v_min_acc 另按实际命中率取最低者。
- low_direction、high_direction 分别在小、大范数下用回归减 FedAvg。fed_length、reg_length 分别在两个固定方向上用大范数减小范数。direction 和 length 是这两对差值各自的平均，interaction 是高范数方向差减低范数方向差。total 为原回归减原 FedAvg，恒等于 direction 加 length。learned_kept 的差是命中次数，R 的差是自然对数损失降幅之差，其余效应为百分点。正负计数以 $10^{-9}$ 为平局容限。
