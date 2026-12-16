# 原 RRS 上的输入加权等谱

[实验结果](RESULTS_ZH.md) · [预先登记的假设和门槛](PROTOCOL_ZH.md) · [原同步方法](../sync_compatibility_20261215/METHOD_ZH.md)

每个任务起点均来自原等谱存档。第一关沿真实原等谱轨迹观察四个写入方向，只有通过才在第二关执行其余三条独立的首轮轨迹。代码沿用[原单轮恢复流程](../one_round_20261213/run.py)、[等谱实现](../adamw_equal_spectrum_20261207/run.py)与[统计迁移](../sync_compatibility_20261215/worker.py)。不会将任何新分支的结果带到下一期。

|标记|实际含义|
|---|---|
|E|原等谱，对 AdamW 提议取极分解|
|W|本端支持集的压缩输入二阶矩|
|P|将支持集二阶矩按 patch 数合并后共享|
|X|另一个客户端的输入矩，每个起点固定一个无固定点排列|

## 复核计数

在本目录执行下列命令。汇总只用 Python 3.10 以上标准库，无需数据集、GPU 或模型。图使用 Matplotlib 和 NumPy。

~~~sh
python3 -B summarize.py
python3 -B diagnose.py
python3 -B figure.py
~~~

- [CHECKS.csv](CHECKS.csv) 和 [RESTORE.csv](RESTORE.csv) 检查完整历史回放与每期 RRS 基。[SHADOW_CLIENT.csv](SHADOW_CLIENT.csv) 为逐客户端、逐候选的统计。[SHADOW_BLOCK.csv](SHADOW_BLOCK.csv) 将同一层同一投影在十个客户端的量求和。两张表均来自同一批 E 的提议，不能当作独立重复。
- [SHADOW_STAGE.csv](SHADOW_STAGE.csv) 和 [SHADOW_SUMMARY.csv](SHADOW_SUMMARY.csv) 由上述表复算。fit_loss 与 val_loss 取实际 FP32 增量相对于未等谱 AdamW 提议的响应误差平方和，分别在支持矩和独立留出矩下计算。val_proposal_energy 为相同提议在留出矩下的响应能量。reduction_pct 为相对降幅，正数更好。val_total_reduction_pct 为先跨端点求和后的降幅，判定使用九点等权的 val_reduction_pct。
- nonzero 与 full_rank 为原提议的非零和满秩块步数。满秩以外的块保留原步，product_fallback 只计满秩后乘积未过检查的块。max_gram_defect 取实际写回增量的列 Gram 除以其平均特征值，再与单位阵之差取 Frobenius 范数并除以 √32，仅统计原满秩块。angle_deg 为相同提议下相对普通等谱的实际权重更新夹角，对非零块平均。
- [LAYERS.csv](LAYERS.csv) 为事后逐层描述。对同一组层先在九点上累计误差，recovered_share_pct 为该组 E 与 W 的误差差值占全模型差值的百分比。各行含多种分组，不能跨重叠分组相加。这一分解不参与预设判据。
- [PER_STAGE.csv](PER_STAGE.csv) 给出第二关每个独立起点的支持数、聚合变化和留出、官方新旧类计数。within 为组内命中，stolen 为组内正确后被另一组抢走，cross 为所有跨组误判，won 与 lost 为相对 E 的逐图正负变化。[CLIENTS.csv](CLIENTS.csv) 是相同留出计数的分端版。[PAIRS.csv](PAIRS.csv) 按起点配对，[SUMMARY.csv](SUMMARY.csv) 在起点间等权。
- [GATE.csv](GATE.csv) 记录实际评估的门槛。所有配对以同种子、同起点为单位，图次只能用于解释变化大小。三个种子共享图像，不能把跨种子累加当作独立样本数。

## 哪个量可能改变

写 $A A^\top=I_r$，令 $D_0$ 是当前未经等谱化的 AdamW 提议，$c=\lVert D_0 A\rVert_F/\sqrt{r}$。先讨论满秩、精确算术。对投影输入二阶矩 $C$，客户端求解

$$
\min_{D^\top D=c^2I_r} L_C(D), \qquad
L_C(D)=\mathrm{tr}\big[(D-D_0)^\top(D-D_0)C\big].
$$

展开二次项，第一项 $c^2\mathrm{tr}(C)$ 与最后一项都不依赖方向。最大化交叉项给出 $D_W=c\,\mathrm{polar}(D_0 C)$，原方法为 $D_E=c\,\mathrm{polar}(D_0)$。若 $C$ 与 $D_0^\top D_0$ 交换且均正定，二者相同。每个方向的**总响应能量** $\mathrm{tr}(D^\top D G)=c^2\mathrm{tr}(G)$ 在任意固定 $G$ 下也相同。可能改变的是更新输出与 AdamW 输出的对齐。

设 $g(G)=L_G(D_E)-L_G(D_W)$。对拟合矩 $C$ 有 $g(C)\geq 0$，对另一个输入矩 $G$ 有

$$
g(G)=g(C)+2\,\mathrm{tr}\big[(D_W-D_E)^\top D_0(G-C)\big].
$$

第二项没有固定符号。这说明为什么需要独立留出矩、汇总矩和换端对照。真实写回以 FP32 增量直接计算两项损失，保留舍入误差。输入统计取任务起点的 patch，未跟随每个本地步重做所有留出图前向。等谱目标不显式包含 CLS 特征、分类损失或不同客户端更新的交叉项。

本端 W 可在客户端保留自己已编码的二阶矩，收到共享 A 后投影为每层 32×32 矩阵，Q/V 共用。12 层 FP64 缓存合计每端 98,304 字节，无需在现有协议外上传训练样本、梯度或新的统计包。这是实现所需的额外常驻小矩阵大小，不含临时缓存，也不等同完整通信量。P、X 仅用于模拟对照。

## 数值实现与运行条件

[steps.py](steps.py) 先调用原 AdamW 和保秩等谱函数。对满列秩 D₀=QH，原等谱步是 cQ。由于 polar(D₀C)=Q polar(HC)，只需对 (cQ)ᵀD₀C 做 32×32 SVD。最后按实际 A 校准每块的权重步长，再写回 FP32。入口检查直接高矩阵 SVD、各向同性、秩亏和零步。给定同一个提议、精确行正交 A 及满秩条件时，等谱步对任意固定输入的总响应能量相同。该恒等式对实际不同训练轨迹、非线性网络和聚合后表现没有保证。

实际前向和训练还需要原 ImageNet-R 数据、已授权模型、各自 T1 状态、T2 至 T10 因子、阶段记录和最终检查点。先按[同步回放](../sync_compatibility_20261215/README.md)准备只读源码、环境和 control.csv。PRIOR 指向已有同步运行目录，其私有 env.sh 提供 PYTHON_BIN、MIRROR、SOURCE_ARCHIVE、ARCHIVED_PYTHONPATH、BASE0 至 BASE2、PATH2 至 PATH4。后六个分别对应三种子的 T1 根目录和后续存档目录。数据、模型、用户环境和逐样本预测不随报告分发。

在专用空运行目录放置本目录程序与启动脚本，使用和本轮相同的设备、容量和环境条件。首次 bash start.sh 只做第一关。通过后才在同目录建立空的 continue.flag 再运行 bash start.sh，共享时钟和互斥锁。实际运行有本次专用的绝对截止时间，复现时须将启动器的截止替换为新批准的预算。RUN_DIR 指向相应的完成目录时，summarize.py 先整理原始分支 CSV，再复算统计。未设置 RUN_DIR 时直接读随仓库分发的表。
