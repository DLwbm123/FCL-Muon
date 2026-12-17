# 历史统计误差传播的离线配对

[报告与结论](RESULTS_ZH.md) · [事前协议](PROTOCOL_ZH.md) · [逐阶段原始计数](PER_STAGE.csv) · [逐期等谱差值与传播分解](PAIRED_STAGE.csv) · [几何诊断](GEOMETRY.csv)

[三种读出与逐期走势](READOUTS.png) · [历史项的旧新类来源](HISTORY.png)

## 用公开计数复算

在仓库本目录使用 Python 3.10 以上版本。第一项只需要标准库，第二项还需要 NumPy、Matplotlib 和中文字体。如果未自动识别字体，可设置环境变量 CJK_FONT 指向中文字体文件。

~~~sh
python3 -B summarize.py
python3 -B figure.py
~~~

[references.py](references.py) 从相邻目录的[同步回放](../sync_compatibility_20261215/PER_STAGE.csv)、[历史状态重置](../equal_headroom_20261213/PER_STAGE.csv)、[联邦条件](../late_pairs_20261212/PER_STAGE.csv)和[竞争诊断](../competition_recovery_20261216/PER_STAGE.csv)取出可核验的旧记录。相同键下的重复字段先核对再合并。只计有独立计数的读出行。T1 使用同一个已完成起点。

[summarize.py](summarize.py) 直接读本次的 CHECKS、PER_STAGE、GEOMETRY 三张表。它先验证覆盖、相邻重算的命中变化、历史误差递推恒等式和所有已有参考计数，再生成 READOUT、PAIRED_STAGE、DECOMPOSITION、INTERACTION、INTERACTION_STAGE 和 ENERGY。[figure.py](figure.py) 只使用公开汇总与几何数据。单图分类分数和特征不在公开包内。

## 配置及字段

- condition 为 default 时采用 α=0.05、10/10，basis 是 rrs 或 pca。seed 0、1、2 各自共享 T1。alpha 为 α=0.5、10/10。partial 为 α=0.05、每期固定 8/10。两个变化条件只有 RRS seed 2。arm 为 equal 或 adamw，分别对应逐步等谱和固定 AdamW。seed 为 mean 仅用于默认条件的三种子等权均值。
- cell 分别为 actual（R，实际递推）、one_step（S，重置上期后按原映射再走一步）和 joint（J，当前完整重算）。两种重算均不反馈到下一期。T1 复用共同起点的总命中，old_n 为 0，未测间隔。三个 T1 行不能算作独立读出。
- 窗口 T2-10 是主分析，T2-4 和 T5-9 为早中后期拆分，T10 单列。T1-10 仅汇总全已见准确率。准确率按正确样本数除以当期本组样本数后先平均各期，再平均种子。差值按原始未舍入计数计算。
- [CHECKS.csv](CHECKS.csv) 每条轨迹一行。readouts 含三个 T1 行。matched 为与既有文件有重合且通过核验的读出行数。terminal_abs 是终态 QKV 最大绝对差。cache 轨迹复用特征，终态差为空，实际图像前向记零。peak_allocated_mib 为该轨迹峰值张量分配，不是整卡占用。
- [PER_STAGE.csv](PER_STAGE.csv) 以 seed、stage、condition、basis、arm、cell 标识一行。samples 和 hits 是全部已见测试样本数、命中数。old 和 new 按真实类别分组，候选仍是全已见类。within_hits 将候选限制在同一组。old_to_new 和 new_to_old 为预测到另一组的所有错例。gain、loss 为相对实际读出 R 的改对与改错，带 adj_ 前缀时改为相邻读出变化，即 S 相对 R、J 相对 S。每张图的 margin 为真实类别分数减最大其他类别分数，取未校准的 LDA 原始分数，按真实组取平均。
- [READOUT.csv](READOUT.csv) 每组窗口的平均表现。all、old、new、within、跨组误判和 lost_to 字段均为百分数。lost_to 只数本组候选下正确、加入另一组后变错的情况。old_contribution 与 new_contribution 使用全已见分母，可相加为 all。margin 使用原始分数单位。
- [PAIRED_STAGE.csv](PAIRED_STAGE.csv) 和 [DECOMPOSITION.csv](DECOMPOSITION.csv) 分别是逐阶段、逐窗口的长表。metric 指明指标，常用 all、old、new。delta_R、delta_S、delta_J 都是等谱减固定 AdamW。H 为 delta_R 减 delta_S，L 为 delta_S 减 delta_J。reset 为各臂 S 减 R，fresh 为 J 减 S。H 也等于 reset_adamw 减 reset_equal。准确率及贡献差均以百分点计，间隔差不换算为百分点。对误判或丢失率，负值有利于等谱。
- [INTERACTION_STAGE.csv](INTERACTION_STAGE.csv) 和 [INTERACTION.csv](INTERACTION.csv) 对以上配对差再做相减。rrs_minus_pca 为同一个种子的 RRS 减 PCA。alpha_minus_default、partial_minus_default 分别为变化条件减同种子标准 RRS。全部列方向一致。
- [GEOMETRY.csv](GEOMETRY.csv) 每个 T2–T10 阶段一行。train_current、train_history 是本期和此前实际入选的训练图数。label_mi 是本期类别与客户端的样本互信息（自然对数）。mean_classes 是每个活跃端的平均类别数。仅用于描述实际分组。mu 表示旧中心误差按旧类平均的平方范数，scatter 为未归一化类内散布误差的 Frobenius 范数平方，其规模受样本量影响。previous、propagated、innovation、total 分别对应上期误差、本期传入项、新增项、总误差的能量。cross 是两倍内积，有正负之分。总量等于传入项、新增项与 cross 之和。amplification 为传入项能量除以上期能量，分母为零时留空。
- [ENERGY.csv](ENERGY.csv) 逐窗口各期能量的等权均值。amplification 只平均分母非零的比值，expansions 为比值严格大于 1 的次数，defined 为有效点数。train_current_sum 是窗口内当前训练图数之和，均值行对种子平均。几何指标本身不代表旧类判别损失。

## 复用原始轨迹

原始回放依赖 [同步环境](../sync_compatibility_20261215/worker.py)、[联邦条件重建](../performance_12h_20261210/design.py)、[特征与读出接口](../spectral_readout_20261212/heads.py)，以及原有训练和离线评估所用的模型、特征或逐阶段因子。无需重新训练。

在独立目录放入本次协议、[run.py](run.py)、[references.py](references.py) 和 [start.sh](start.sh)。在本报告目录运行 python3 -B references.py 并将该独立目录作为唯一参数，生成 anchors.csv。启动脚本读取环境变量 PRIOR 指向原同步回放环境（含 env.sh、control.csv 和相关模块），END_BY 为绝对截止秒。输出按轨迹编号写入。仅 verified 文件存在时跳过相应轨迹。所有轨迹成功后，将原始聚合表目录作为唯一参数交给 summarize.py 即可重建三张输入表和后续汇总。
