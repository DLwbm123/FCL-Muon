# 复现连续聚合比较

[三种子实验报告与曲线](RESULTS_ZH.md) · [主结果和分段对照](SUMMARY.csv) · [逐阶段命中](PER_STAGE.csv) · [逐轮写入](ROUNDS.csv)

[冻结协议](PROTOCOL_ZH.md)界定训练、消融与判断。F = 等谱客户端与原 FedAvg，W = 同配置客户端与普通加权回归。主结果按原始 all-seen LDA 读出。W 从同一 T1 真正训练至 T10，F 通过真实因子回放，回放器只读归档。没有把之前六个单轮分支当作完整训练。

## 公开表格的计算

在本目录运行 `python analyze.py`。只依赖 Python 3.10+ 标准库。若要避免写入现有结果，最后一个参数传入已存在的独立输出目录。按三种子、每种子十阶段的命中和分母重算 `PAIRED.csv`、`SUMMARY.csv`、`GATE.csv`。主要原始表如下。

- `PER_STAGE.csv` 每行一个 seed、stage、arm。`hits` 是全部已见类正确数，`old_hits` 和 `new_hits` 是各自样本在全类别下的正确数，`within_hits` 后缀限制候选类别。组内正确数减去全类别正确数即被另一组抢走的数。`old_to_new` 和 `new_to_old` 包含所有跨组错误，不要求组内正确。`centered_hits` 固定按每 20 类任务块减去组内平均 logit，只作辅助。没有用测试样本类别决定预测时的候选集合。
- `prior_hits` 是本轨迹上一阶段判对的图次。`prior_lost`、`prior_gained` 是其中丢失以及从此前错误恢复的数。`common_hits` 是两条轨迹上一阶段都判对的同一批旧图，`common_kept` 是各自在本阶段仍判对的数。此处的保持跨越**整阶段**，包括新增 20 个类别带来的竞争。不能直接与先前固定类别集的单轮保持率合并。`t1_merged_hits` 是共同起点在合并后模型上的实测。T1 主分数取原档。
- `FLOWS.csv` 对相同测试图在两臂间配对。H 为全类别判对，J 为组内正确但全类别判错，I 为组内也错。行内 `H_to_J` 等从 F 到 W。`direct` 是 J→H 减 H→J，`other` 是 I→H 减 H→I。不同阶段可重复出现相同图像。
- `COHORTS.csv` 固定类别到达任务 source，跟踪同批测试图从该任务至后续各阶段的命中、丢失和恢复。`kept` 只比较到达阶段与目标阶段，不要求中间每一步都判对。
- `PAIRED.csv` 中 pp 为 W 减 F。`SUMMARY.csv` 的 main / early / middle / late / end 分别为 T2–10 / T2–4 / T5–7 / T8–10 / T10。F 和 W 行为百分数，W-F 行为百分点。`ten` 仅在 main 中给出含 T1 的全程 AIA。分阶段先合并图像再等权，三种子等权。
- `ROUNDS.csv` 与 `BLOCKS.csv` 来自 W 训练中的同轮 10 份客户端端点。F 列指同轮按样本加权的 FedAvg 提议，**与独立 F 轨迹的迭代状态不同**。R 是 W 减去该轮均值。`loss` 为对各客户实际增量的二阶矩加权拟合误差，`current` 与 `history` 是每 token 平均线性响应平方，`step` 为实际 BA 联合 Frobenius 范数。`peak` 为单块 B 最大奇异值，A 行正交时与 BA 一致。块序为零基层号乘 2，Q 偶 V 奇。
- `COSTS.csv` 从 W 实际检查点统计，含样本访问量、优化步、写入误差、阶段净更新范数、RRS 实际编码字节及原协议记账小计。RRS 字节已在小计内，不能相加。部署模拟器使用与原档一致的逐客户上传包，无需再上传二阶矩。该假设依赖服务端能看到对应端点与统计包，若只允许匿名求和则还需安全计算配对乘积。此处没有评估差分隐私或完整分布式通信。

## 描述性分解与曲线

运行 `python diagnostics.py` 可复算以下三表，独立于预设判定。它们只读公开数据，未参与训练和选模。运行 `python figure.py` 可从 `PAIRED.csv` 和 `COHORT_GAPS.csv` 重画两张图，需额外安装 Matplotlib。两条命令同样接受一个现有输出目录作为可选参数。

- `HIT_CHANGES.csv` 在原始全类别预测上比较 F 和 W。计数按图次求和，pp 列按阶段与种子等权。分母取全体已见图时，旧、新两行的 `all_contribution_pp` 相加等于 AIA 差，组内各自等于 `within_contribution_pp` 减 `stolen_penalty_pp`。分母限于各自组时，有两种分解。准确率差等于组内差减被抢比例差，也等于同图直接翻转净值加其他翻转净值。J 和 I 之间可以互相转变，故两种分解中的分项一般不同。
- `GEOMETRY.csv` 先对每轮 24 块合计，再对各轮的比值等权。拟合误差降幅为百分比，步长为范数比，当前和历史响应均为平方量之比。`last_*_R_pct` 仅度量增量差 R 在最后一层 Q/V 的线性响应平方占全部 12 层的百分比。这里使用 RRS 的 patch 统计，无法从比例直接推断 CLS 特征、旧类损失或投影能保住的命中。
- `COHORT_GAPS.csv` 每行对应一批首次出现在 source 的测试图在阶段 stage 的配对结果。报告三个种子的准确率差及等权均值、累计图次和净命中数。使用 `COHORTS.csv` 的原始分类计数，主对角线对应每组刚引入时的准确率差。

## 训练与回放

需要具备使用原 ImageNet-R 数据、预训练权重以及归档检查点的权限。运行环境沿用原冻结依赖和资产校验，参考 [三种子原实验](../rrs_spectrum_replication_20261207/)、[只读回放](../spectral_readout_20261212/REPRODUCE.md) 和[配对回归](../aggregation_20261213/README.md)。按实验选择配置环境变量，不把路径参数加入进程名。

1. 建独立运行根，把本目录的 `worker.py`、`matrix.py`、`review.py`、`driver.py`、`start.sh` 放入。将 `../rrs_spectrum_replication_20261207/PER_STAGE.csv` 作为 `control.csv`。设 `PYTHON_BIN` 为实际解释器，`SOURCE_ARCHIVE` 为原运行代码根，其下有 reports、code 与 vendor，`ARCHIVED_PYTHONPATH` 为其余原训练依赖、fcl 与镜像入口。`ENDPOINTS` 对应 `../aggregation_20261213/`，沿用 compare 与 aggregate 的正规方程和阈值。`MIRROR` 对应 `../spectral_readout_20261212/`，复用 measure、heads 与 safety。
2. `BASE0`、`BASE1`、`BASE2` 指向各自原始共同 T1 归档根。`PATH2`、`PATH3`、`PATH4` 分别指向 seed 0、1、2 原等谱的真实因子和阶段记录。`bash start.sh` 在物理 GPU7 启动受限队列。`queue.log` 包含各进程退出情况。非零退出需先排错，同一时钟内可用同一入口从 `latest.pt` 续跑。每轮完成即保存诊断，任务结束合并前保存轻量因子。守护取单一目录锁。
3. 全部训练成功后，`PHASE=1 bash start.sh` 在原目录和同一时钟内启动逐阶段回放。使用相同顺序构造 OAT64 均值、Full rank64 散布以及原 LDA。每阶段先检查 F 与原档、W 与训练时主指标及新旧组计数相符，再按样本身份和类别核对配对。只保留汇总。
4. 将每个数字子目录的 `stage*.json`、`round*.json` 及根目录 `scores_*.csv`、`flows_*.csv`、`cohorts_*.csv` 以原层次放到私有收集目录，运行 `python collect.py INPUT OUTPUT`。INPUT 为收集根，OUTPUT 为存在的输出目录。程序复核原始存档、权重步、样本数、各轮求解、子块总和与读出。复现公开表格不要求用户提供这些私有中间产物。
