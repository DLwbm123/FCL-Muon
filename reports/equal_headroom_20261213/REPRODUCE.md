# 复核原等谱历史失配

## 从公开计数复算

在本目录执行以下命令。只需 Python 3.10 以上标准库。请保留同一提交中相邻的 [原始读出表](../spectral_readout_20261212/PER_STAGE.csv) 和 [联邦条件表](../late_pairs_20261212/PER_STAGE.csv)。

```sh
python3 -B summarize.py
python3 -B figure.py
python3 -B archive.py
```

[ARCHIVE_READOUTS.csv](ARCHIVE_READOUTS.csv) 是单独的回顾性数据。archive.py 默认读取这张表，核对首次阶段、分母及上轮公开的 seed 0 计数，与原等谱主读出按同一种子和阶段汇总。需要从原始训练记录导出时，令环境变量 EXTRACT=1，提供 PATH2、PATH3、PATH4 后运行此脚本，把标准输出写入该表。输入仅为存档的 metrics.json，统计原始 all-seen 混淆矩阵的对角线与样本数，未触发新的模型计算。

[PER_STAGE.csv](PER_STAGE.csv) 的每行是一个轨迹、阶段和统计来源的组合。hits 表示在所有已见类中分类正确的张数。old 和 new 按真实类别分组，within 另将候选限制到对应组。gain 和 loss 分别计同一批样本中，原读出错而干预后对、原读出对而干预后错的张数。只公开总数。T1 没有旧类，直接继承共同起点。

[SUMMARY.csv](SUMMARY.csv) 先按当期分母算各项准确率，再取阶段均值。百分数用 pct，干预减原统计的百分点用 pp。T1–10 只汇总 all。旧、新类贡献以当期全部测试样本为分母，相加得到总体。其余旧类率、新类率分别以真实旧类、真实新类样本为分母。seed 为 mean 的行只合并主分析的三个种子。数字未先四舍五入。

[CURVES.csv](CURVES.csv) 保留逐阶段联合与分项替换差。actual 为递推的 OAT64 中心及 Full 散布，center、scatter 分别只重算对应项，joint 两项都重算。下标 0、1 分别表示沿用与重算，第一位为中心，第二位为散布。联合效应包含交互项

$$
I = a_{11}-a_{10}-a_{01}+a_{00}.
$$

one_step 从上一阶段的重算统计出发，仍使用原轨迹当期拟合的两个不同映射。以 $\mu,S$ 表示递推中心和散布，星号表示重算。$A,b$ 为真实 OAT64 中心映射，$T$ 为真实 Full 散布的线性映射。旧类按行存放。新类中心保持原值。重置历史后的两项为

$$
\mu_{\text{old,step}}=\mu_{t-1}^{*} A^\top + b,\qquad
S_{\text{step}}=S_t + T(S_{t-1}^{*}-S_{t-1})T^\top .
$$

one_step_pp 等于重置此前统计后的得分减原得分。current_given_reset_pp 等于联合重算减重置后的得分。两者之和等于 joint_pp。OAT 带宽和权重沿用原轨迹，重置不涉及重新拟合映射。因此这只是固定顺序的分解。

common 将所有旧类中心统一加上真实残差的类均值，cohort 按类别首次出现的任务分组加上各自组内的平均残差。两者均使用原散布，均无法在无回放条件下直接获得。

[DIAGNOSTICS.csv](DIAGNOSTICS.csv) 和 [ERROR_SUMMARY.csv](ERROR_SUMMARY.csv) 中的能量和相对误差使用 0 到 1 对应 0% 到 100% 的比例单位。mean_l2 为旧类中心欧氏误差的类均值，scatter_relative 为相对重算散布的 Frobenius 范数误差。公共、阶段间、阶段内三份能量按旧类等权。若 $E_c=\mu^*_{t,c}-\mu_{t,c}$，则

$$
\sum_c\|E_c\|^2 = C\|\bar E\|^2 +
\sum_c\|\bar E_{g(c)}-\bar E\|^2 +
\sum_c\|E_c-\bar E_{g(c)}\|^2 .
$$

客户端 $k$ 的当前样本残差为 $r_{ki}=z_{ki}^{t}-(z_{ki}^{t-1}A^\top+b)$。将 $\bar r_k-\bar r$ 逐行拼成矩阵，$\bar r$ 按样本等权。令 $Q$ 是这个矩阵行空间的一组正交列基。报告 $\|EQ\|_F^2/\|E\|_F^2$，分别使用真实递推误差 total 和按上式重置后留下的误差 step。real 用真实客户，shuffle 保持各客户样本数量，conditional 另保留每位客户各类的样本数量。后两者分别取 16 次打乱的均值。这里测量方向对齐程度，无法用这个比例推算可以挽回多少分类错误。

## 从受保护的归档重新前向

复用[原等谱轨迹环境](../spectral_readout_20261212/REPRODUCE.md)的 PYTHON_BIN、ARCHIVED_PYTHONPATH、SOURCE_ARCHIVE、PREVIOUS、BASE0/1/2、REF1、PATH2/3/4/6。MIRROR 指向原回放目录，其中包括同版本 forward.py、heads.py、measure.py、safety.py、table_2.csv 至 table_6.csv 以及 ENDPOINT.csv。联邦额外条件沿用[划分函数](../performance_12h_20261210/design.py)，分别读取原队列与后期续跑队列的 3、5 号目录。数据清单和权重路径由冻结环境提供。

将 evaluate.py 和 start.sh 放到独立的运行目录并设置以上环境变量，在已授权 GPU7 的主机上执行 bash start.sh。七条轨迹共用首次启动的时钟。已完成的轨迹凭 verified 文件跳过，未完成的轨迹从共同 T1 回放。所有原始轨迹保持只读。单独的重算分支只读取已见的训练图像，任何真实递推状态均不读取这条分支。当前任务的训练样本前向在两个分支间共用。测试标签只用于计数。

将 counts、errors 和 verified 开头的聚合 CSV 置于同一个结果目录，运行 python3 -B summarize.py 后接该目录路径即可导入并复算。编号 2、3、4 为原等谱，8、9 为 α 和参与率检查，6 为 ImageNet-R AdamW，5 为 CIFAR-100 等谱。[CHECKS.csv](CHECKS.csv) 给出核对阶段数、T10 合并 QKV 权重的最大绝对误差及前向样本访问总数。T1 读取存档混淆矩阵，T2–10 独立复算。T10 比较的是对应的 QKV 权重，未宣称全模型逐张量一致。私有路径、图像、逐样本数据、环境记录和模型权重均不公开。
