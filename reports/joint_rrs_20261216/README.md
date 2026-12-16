# 共享子空间与本端等谱更新的联合检验

[实际结果](RESULTS_ZH.md) · [预先登记的七组对照](PROTOCOL_ZH.md) · [客户端筛查](../input_equal_20261216/RESULTS_ZH.md) · [原同步方法](../sync_compatibility_20261215/METHOD_ZH.md)

## 复算

在本目录运行以下命令。前两项只需要 Python 3.10 以上标准库，第三项依赖 NumPy、Matplotlib。最后一项仅用 NumPy 和合成矩阵核对两个目标的梯度、约束、退化谱和零提议，不需要模型或 GPU。

~~~sh
python3 -B summarize.py
python3 -B profile_layers.py
python3 -B figure.py
python3 -B validate.py
~~~

请保留同一仓库的 [input_equal_20261216](../input_equal_20261216/) 目录。复算时会直接核对 E 和 W 的原始逐起点、逐端计数，以及原轨迹步数。仅在从专用实验目录首次整理结果时设置 RUN_DIR。

|文件|含义|
|---|---|
|[PER_STAGE.csv](PER_STAGE.csv)|每种子、每个起点、每个臂的聚合步长、相对 E 权重差异与实际命中。old、new 使用锁定的官方测试集合，val 使用当期训练内留出|
|[CLIENTS.csv](CLIENTS.csv) · [CHANGES.csv](CHANGES.csv)|按匿名端拆解的留出新类计数，以及新增五臂相对 W 的逐样本得失汇总。within 表示组内命中，stolen 表示组内正确后输给另一组，cross 表示所有跨组误判|
|[MEANS.csv](MEANS.csv) · [PAIRS.csv](PAIRS.csv) · [SUMMARY.csv](SUMMARY.csv)|准确率百分数、按起点配对、按种子和跨种子等权平均。JW 表示 J 减 W，interaction 为 (J−R)−(W−E)。pp 为百分点，net 为净图次|
|[CERT.csv](CERT.csv) · [BASIS.csv](BASIS.csv)|每层的两种求解与同空间对照，及其逐起点汇总。client_drop、pooled_drop 是各自目标相对原基的减少量，正值有利。两种目标都忽略与基无关的加性常数，不能将值解释为损失百分比|
|[PROFILE.csv](PROFILE.csv)|事后求解器诊断。J_wins 表示在分端目标上 J 严格优于 K 的次数，near_history 指实际历史迹与上界相差不超过万分之一的层次，capped 指 16 步预算全部用完。不进入门槛|
|[TRAINING.csv](TRAINING.csv)|每个新增臂的支持数、访问数、优化步数和实际权重步长之和。round_max_norm_error 为全轮最大绝对范数误差，D 不做等谱化。round_rank_warning 为 R 的秩缺口总和或 J/K/G 的截断、回退块数。两个轮级字段在各端重复呈现，不可再次相加|
|[CHECKS.csv](CHECKS.csv) · [RESTORE.csv](RESTORE.csv) · [GATE.csv](GATE.csv)|原存档终点回放、每阶段基核对，以及完整轨迹的放行条件|

## 服务端计算

[choice.py](choice.py) 仅用 S 获得各客户端在候选坐标中的隔离提议。[solver.py](solver.py) 在支持的 64 维空间中作约束搜索，再将实际 FP32 基放回原始 768 维统计上验算。[trainer.py](trainer.py) 通过原训练器独立执行首轮。[evaluate.py](evaluate.py) 在每个点全部臂锁定后，以 S 的前后特征重建统计头。W 的留出计数需逐端复现，E、W 的测试计数从前一实验复用。原始存档只用于恢复，前一轮的全类别测试不重跑。

令 $Z=[Z_+,Z_-]$ 为当前相对历史响应的 64 个广义方向，满足 $Z^\top MZ=I$。取 $X=Z_++Z_-L$。由于不同方向在两个二次型下都正交，

$$
 X^\top(S-\lambda_{32} M)X = D_+-L^\top D_-L.
$$

右端半正定保证子空间任意非零方向的相对响应均不小于 $\lambda_{32}$。欧氏 QR 及其后的正交对齐保持张成空间。它们不保证历史迹下降，故另检验 tr(AHAᵀ)。记录中 worst_ratio 为 FP32 生成的基在原矩对上的最小广义响应除以理论下界，history_ratio 以未正则的历史迹作比值。sine_F 为候选在原空间正交补的 Frobenius 范数，displacement 还包含空间内换基引起的坐标变化。

对 V 的每个非零提议，服务器先解析消去客户端输出方向，故目标含 $\mathrm{tr}\sqrt{V^\top K V}$。其导数是 $KV(V^\top K V)^{-1/2}$。若候选坐标的 QR 为 $Y=VF$，目标对 V 的欧氏梯度为 G，因目标对右正交变换不变，对 Y 的梯度为 $(I-VV^\top)G F^{-\top}$。数值保护、回退和 J、K、G 各自的约束见协议。搜索只承诺验收后可行，不承诺全局最优或实际长期增益。

## 复现实训的前提

在专用空目录放置本目录程序。PRIOR 沿用[同步回放的只读环境](../sync_compatibility_20261215/README.md)，CONTROL 指向已经完成的[客户端配对运行](../input_equal_20261216/README.md)，需有当时使用的 engine.py、steps.py、assess.py、分支因子、匿名计数和启动时钟。实际运行者需准备自己的有效预算和适用时钟，采用原有数据和环境校验、设备、容量与互斥要求。运行 bash start.sh。没有来自外部的数据下载。仅公开代码与聚合统计，未提供图像、模型、训练梯度、逐样本预测和机器环境。
