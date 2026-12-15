# 历史判别响应与无回放统计迁移

[事前协议](PROTOCOL_ZH.md) · [结果和研究判断](RESULTS_ZH.md) · [逐阶段](PER_STAGE.csv) · [三种子同阶段](BY_STAGE.csv) · [原始汇总计数](CANDIDATES.csv) · [一致性检查](CHECKS.csv)

## 从公开计数复算

在本目录执行。汇总和事后诊断只需 Python 3.10 以上标准库，图使用 matplotlib。读取公开 CSV 不需要权重或图像。

~~~sh
python3 -B summarize.py
python3 -B diagnose.py
python3 -B figure.py
~~~

- [CANDIDATES.csv](CANDIDATES.csv) 的主键为 seed、stage、candidate。每个种子九期，每期 12 个干预。candidate 为 0 到 11，同一 pair 内只改变左奇异方向。候选 0 是该期真实存档最后一块 V 的增量，其他层都保留在上期末。所有候选的统计头均重建。零写入用相同的当前图像重建读出。
- H、C、G、T、D、P 分别为历史能量、类条件输入均值、历史导数平方、迁移预测导数平方、有符号差平方、同届循环错配。各组数值单位不同，只在同一起点和同一指标内比较大小。P 包含同届全部 19 个非零循环平移。每个预测只生成一次，同时检验所有终点。
- n 为旧类图像数。base_hits、hits 为零写入和候选在旧类内部的正确数。lost、gained 分别为由对到错和由错到对的图次。主终点 loss = lost − gained = base_hits − hits，越高越差，除以 n 不改变该期候选排序。base_seen、seen、seen_loss 允许加入当前新类竞争，但分母仍为旧类。gap_loss 为旧类内部真实间隔下降，正数表示变差。
- mismatch 为旧测试样本的同届均值与散布按冻结 v 得到的有限步判别量变化，减去从当前训练图推算的对应变化后取平方平均。recent 指刚刚结束的上一届，earlier 指更早各届。T2 不存在 earlier，此处缺项不当作零差。
- [PER_STAGE.csv](PER_STAGE.csv) 含各个种子、阶段、终点和配对类型。筛选 target 为 loss 且 pairs 为 all 得到协议主表的 27 行。within 只比较同右侧能量的 6 对，across 只比较其余 60 对。possible、usable 和 truth_ties 分别为总对数、真实损失不同的对数、真实损失并列的对数。ties_ 前缀各列只在可比对中统计预测并列次数。预测高的方向损失也更大计 1，预测并列计 0.5，反向计 0。零可比对留空。
- [BY_SEED.csv](BY_SEED.csv)、[BY_STAGE.csv](BY_STAGE.csv)、[SUMMARY.csv](SUMMARY.csv) 均报告等权排序一致率（%）及 D 减各组（百分点）。全程先对同一种子的可评价阶段等权，再对种子等权。possible 和 usable 只描述信息量，不给可比对较多的阶段更大权重。
- [COVERAGE.csv](COVERAGE.csv) 与 [GATE.csv](GATE.csv) 给出一次候选比较下的误差范围、同届及最近邻覆盖、各判据原值。每张图可能跨候选和阶段重复出现。覆盖率的分母为各候选相对零写入的新增错误图次。
- [CHECKS.csv](CHECKS.csv) 每个种子每期一行，记录更新秩、步长、每端历史 Gram 迹与存档的最大相对差、旧对数量、历史 token 数、带宽、恢复及重放误差、测试读取与预测锁定的次序。band 为 inf 时采用等权。

[DIAGNOSIS.csv](DIAGNOSIS.csv) 是看到首个种子后增加的解释性分析。actual_stat_vs_net 和 actual_stat_vs_margin 使用测试端实测的统计失配，分别核对它与真实旧类失分、间隔损失的排序一致率。D_vs_G 和 D_vs_P 是两种预测排序彼此的一致率。one_image 是真实净失分恰好差一张的候选对数。该表不生成额外候选，不改变六组或通过条件，不能当作可部署预测结果。

## 复现离线前向

需另备原授权 ImageNet-R 数据、[同协议环境和任务划分](../sync_compatibility_20261215/README.md)、原先的 T1 检查点、三条等谱 FedAvg 轨迹的任务因子及终态。当前仓库只提供算法和汇总证据。保持原冻结运行树的环境与资产校验，禁止将私有路径、原图、权重、样本级分数、导数矩阵或登录信息提交。

1. 为新运行建立独立的可写目录。把 [run.py](run.py)、[start.sh](start.sh)、[job.sh](job.sh) 放入该目录。PRIOR 指向原同步核验工作目录，包含该轮的 worker.py、prepare.py、fitcheck.py、limits.py、control.csv 及指向已有环境和各私有存档的 env.sh。工作程序沿用 [worker.py](../sync_compatibility_20261215/worker.py) 的 restore、paths、selected 和 actual。[旧聚合验证的 heads.py](../spectral_readout_20261212/heads.py) 由原运行环境提供。使用前核实授权、挂载和 GPU。启动器绑定指定物理卡的 UUID，所有阶段共享一份首次启动时钟和硬截止。沿用的磁盘守卫在 2.5 GB 就会提前停止，比协议 6 GB 更保守。
2. 历史 Gram 使用 T1 检查点的累积值。T2 起沿用 [原选基拆分](../../research/route_compare_20261102/pilot.py) 的客户端支持子集，按原包编码后累加，按实际 token 数归一。计算类条件输入均值、类别对导数、拟合统计迁移仍用各端全量当期训练样本。每端和每个阶段核对原始矩阵的迹，末期检查完整矩阵。该筛查没有新增划分。
3. 在本次限定环境执行 bash start.sh。程序从每个种子的 T1 开始。预测时收集最后一个注意力块的 CLS 残差和投影前输出，计算每头的注意力加权输入。对 V 更新 U，注意力系数不变，可直接将该头的加权输入乘以 U 对应的行，再从输出投影、MLP、归一化继续前向。每期在原网络上显式注入真实 V 增量核对。导数来自出生点的向量雅可比积和当前的雅可比向量积，模型权重不求优化梯度。导数核对分别用独立的前向方向导数和对称回归差分。
4. 每种子先产生 predictions 和 checks 两张表，原子落盘并设为只读。随后才复原相同种子，按顺序在旧类测试图上评估，生成 observed 与 testchecks。若中断，重启需要重建该种子的所有预测及头，并与已封口的文件完全一致。只复制每种子上述四张不含图像或样本级信息的 CSV 到本地私有目录。把本地目录作为 summarize.py 唯一参数可重建 CANDIDATES.csv 及 CHECKS.csv 和公开汇总。
5. 这里用未投影的每类对导数检验信息价值。它们只在工作进程内存中存在。没有实装或验证通信压缩、端到端联邦通信或隐私保护。按同一全局统计点计算的样本导数可加，这里的集中式离线求和用于模拟该量。
