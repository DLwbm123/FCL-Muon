# 同步 ImageNet-R 的竞争可恢复性诊断

[中文报告](RESULTS_ZH.md) · [事前协议](PROTOCOL_ZH.md) · [逐期零损失恢复](PER_STAGE.csv) · [逐期配对](PAIRED_STAGE.csv) · [全部精确曲线](FRONTIER.csv)

本目录只处理固定编码器和分类头的事后分析。候选类别是否属于当期由类别索引决定。单次预测无需查询测试图像的任务号。寻找最优偏移时使用了测试答案，因此不发布为可部署成绩，不用于改变 AdamW 或等谱训练。

## 直接查看曲线

下图放大每一对原始旧类准确率附近，点的横纵坐标都按该组真实图像数换算为百分数。每一格独立缩放。白心圆表示零偏移，菱形表示不牺牲旧类时的最高新类准确率。两者重叠说明在该点没有多恢复一个新类命中。图中阶梯仅连接相邻的可达整数，空档不插值。

|读出|seed 0|seed 1|seed 2|
|---|---|---|---|
|实际递推|[T2–T10](CURVE_actual_0.png)|[T2–T10](CURVE_actual_1.png)|[T2–T10](CURVE_actual_2.png)|
|仅重算旧中心|[T2–T10](CURVE_center_0.png)|[T2–T10](CURVE_center_1.png)|[T2–T10](CURVE_center_2.png)|

[各自零损失恢复图](ZERO_LOSS.png) · [同旧类命中比较图](MATCHED.png) · [四方共同目标上的旧中心影响](FIXED_OLD.png)

## 复算

在本目录运行以下命令。前两项只需 Python 3.10 以上标准库。图使用 NumPy、Matplotlib 和中文字体，必要时设置 CJK_FONT 为可用字体文件路径。

~~~sh
python3 -B validate.py
python3 -B summarize.py
python3 -B figure.py
~~~

[validate.py](validate.py) 暴力枚举 20,736 个小例子，覆盖恰好平分、同一分差的多张旧图和新图、重复阈值造成的不可达命中、0 和无穷两端。[summarize.py](summarize.py) 读取 PER_STAGE、FRONTIER 和[存档对照](../sync_compatibility_20261215/PER_STAGE.csv)，核验所有曲线的可达整数、单调性、零偏移、组内上限及最优恢复，再重建配对和汇总表。该操作不需要模型或网络。以原图和模型验证最小旧类分差等逐样本量需要原实验环境。

## 表格与分母

每行的 arm 等于 equal 或 adamw，cell 等于 actual 或 center。所有臂保持 RRS 和 FedAvg。center 只替换原 LDA 的旧类中心，完整保留本轨迹、本阶段的散布和新类统计。成对差值一律取等谱减 AdamW。

- [CHECKS.csv](CHECKS.csv) 每条轨迹一行。记录 T1 至 T10 的覆盖、T2 起两种头的核对数、特征来源、实际图像前向量和峰值张量显存。缓存路线不读取模型终态，终态参数差留空，前向量为零。
- [PER_STAGE.csv](PER_STAGE.csv) 每个种子、阶段、臂和读出一行。zero_old、zero_new 是原始旧、新类命中，old_ceiling、new_ceiling 是只在本组候选内可达到的命中。eligible 是新类组内正确、全候选下被旧类抢走的图次。protected_new 是旧类命中完全不变时的最佳新类命中。recovered 为它相对 zero_new 的增量。delta 为一个实现该结果的非负偏移，零收益取 0。gain_pp 用新类图数作分母，all_gain_pp 用全部图数作分母。两者均为百分点。
- [FRONTIER.csv](FRONTIER.csv) 每条曲线用闭区间压缩。同一行内，旧类命中从 old_first 到 old_last 的每一个整数均能达到，最佳新类命中都等于 best_new。缺失的整数不可达，禁止填零或插值。逐整数查找可精确还原每个点。未发布单图分差和身份。
- [RECOVERY.csv](RECOVERY.csv) 各自零损失结果。gain_pp 是逐期逐种子等权的百分点。recovery_pct 是逐点恢复比例的均值，分母为各自 eligible，分母为零时略去。pooled_recovery_pct 是累计恢复图次除以累计 eligible。图次在阶段和种子间可能重复。
- [PAIRED_STAGE.csv](PAIRED_STAGE.csv) 原始差、自身旧类不变后的差，以及精确匹配旧类之后的新类差。own_protected_new_gap_pp 对应的两组旧类率可能不同。
- [TARGETS.csv](TARGETS.csv) 逐点的精确旧类目标和新类结果。low 与 high 分别为两臂零偏移旧类命中的较低值与较高值。equal_native 和 adamw_native 分别固定到各臂的原值。common4 固定到两头两臂四个原值中的最低值，跨头比较保持同一目标。状态字段 ok 表示可达，ceiling 表示超过旧类内部上限，tie 表示分数并列导致跳过该命中数。ceiling_shortfall 只计超出上限的图次。目标未达到时，目标减原始命中只表示所需变化。两臂有一边不可达，配对差留空。
- [MATCHED.csv](MATCHED.csv) 各目标的窗口汇总。covered 为两边都能达到目标的起点数，points 是总起点数。先按每个起点的图像数算率，再对有效起点等权。seed 为 all 时，每个有结果的种子与阶段组合计一次。缺失点不补值。
- [REGIONS.csv](REGIONS.csv) 各曲线对在共同精确目标上的比较。high_retention 从较低原值开始，strict 从较高原值开始，full 从零开始。n_possible 为下限至较低组内上限的整数总数，n_targets 为共同可达数。wins、ties、losses 是该起点内按整数目标计数，mean_gap_pp 是该起点内的等权平均准确率差。
- [BANDS.csv](BANDS.csv) 对每个有效起点的曲线区域均值再等权平均。wins、ties、losses 按起点均值的符号计数。win_pct、tie_pct、loss_pct 则是起点内目标胜平负比例的等权均值，不能当作独立样本的显著性证据。
- [COMMON4.csv](COMMON4.csv) 和 [SENSITIVITY.csv](SENSITIVITY.csv) 仅把四条曲线均可达到同一旧类目标的点纳入跨读出差异，分别给出每个种子每期与各时间窗数据。

## 有原始档案时的回放流程

[run.py](run.py) 在 [原回放环境](../sync_compatibility_20261215/README.md) 中复用相同的 T1、逐期因子与 V0 特征。原环境中的 worker.py、heads.py、fitcheck.py、prepare.py、limits.py、control.csv 与冻结模型源代码均需可用。保持原始顺序和批次。等谱三个种子及固定 AdamW seed 2 顺序载入因子，重建各期统计并核对终态。固定 AdamW seed 0、1 使用既有逐阶段特征，仍在同一设备上重算分类分数。只进行前向计算、统计构造和读出。

在专用运行目录放置本目录的 PROTOCOL_ZH.md、run.py、sweep.py 和 start.sh。将[原回放计数](../sync_compatibility_20261215/PER_STAGE.csv)作为 anchors.csv 放入目录。PRIOR 指向有原始环境入口 env.sh 的只读回放目录，END_BY 是绝对截止 Unix 秒。设备、时限和存储约束按[启动脚本](start.sh)执行。已完整核验并产生 check 文件的轨迹可跳过。只有成功抵达终态才计入结果。原始运行目录中的三类聚合表齐备后，向 summarize.py 传入该目录作为唯一参数即可生成本报告的输入和汇总。

[sweep.py](sweep.py) 按真实分差枚举决策变化，并通过独立的排序查找核对每个整数命中上限。零偏移和选出的零损失点逐图核验。公开材料只含分析代码、匿名计数、代表性整体偏移、图和说明，不含原图、模型文件、逐图预测或机器环境。
