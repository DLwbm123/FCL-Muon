# ImageNet-R 的首轮聚合与新类判别

[结果报告](RESULTS_ZH.md) · [运行前协议](PROTOCOL_ZH.md) · [本地到聚合的命中流向](LOCAL.csv) · [逐客户端](CLIENTS.csv) · [最弱客户追踪](WORST.csv) · [预设判断](SCREEN.csv)

## 口径

两个种子分别在 T2、T5、T10 从原等谱轨迹开始，仅执行该任务的第一轮。起点间不传递实验分支。每个起点只产生一批真实客户端端点，先确定全部候选，再用固定的判别头在各客户自己的 V 上做配对。V 只有该任务的新类图像，判别时可在全部已见类中选择。所有结果都是单轮诊断。新→旧误判和旧类真实保持需要不同的评估样本。

| arm | 含义 |
| --- | --- |
| start | 本轮开始的同一编码器 |
| local | 每个客户在自己的 V 上使用自己的训练端点。只作诊断 |
| fedavg | 按训练样本占比平均，原程序 FP32 部署值 |
| regression | 普通加权回归，在原共享 A 上按各自输入二阶矩拟合，无谱与历史约束 |
| mean | 同谱平均聚合，以训练样本占比加权优化平均响应失真 |
| joint | 新方法，优化所有客户中最小的响应失真改善，与 mean 使用相同的两个约束 |
| shuffled | 仅在 joint 求解时将统计循环错配一位，评估仍用正确配对 |

固定头使用上一阶段 OAT64 中心和 Full rank64 散布以及当前 F 的起点特征中心。每位客户的竞争损失为正确类别与全部旧类竞争时的负对数概率，单位为自然对数。R 等于起点竞争损失减当前损失，正值为改善。该损失不包含其他新类作为竞争项。另报新类内部交叉熵和全类别实际命中。指标设计见[原判别口径](../one_round_20261213/PROTOCOL_ZH.md)。

## 查表

- [CLIENTS.csv](CLIENTS.csv) 每个 seed、stage、slot、arm 一行，含 60 个客户端位置 × 7 种状态。slot 为模拟客户编号 0 到 9，仅同一起点内有配对意义。fit、query、val 是三个互斥子集大小。weight 按 fit + query 的训练样本数计算。visits、steps 是同一份本地训练的访问与步数，跨 arm 重复显示，不能重复计费。tokens 为每层不含 CLS 的支持集 patch 数。
- [LOCAL.csv](LOCAL.csv) 每起点的本地学习、聚合损失及各组救回数量。计数仅在同一图像上判定。比率分母为零时留空。
- [BY_POINT.csv](BY_POINT.csv) 每个起点、每个组的损失、最小与最差两人平均 R、最低准确率、固定客户、真实命中流向、响应指标。min_delta 是同一客户相对 FedAvg 的 R 差中的最小值，不能用两组各自最小值相减替代。
- [WORST.csv](WORST.csv) 每起点、每种定位规则一行，横向追踪同一客户。fixed_Q 由 Q 上 FedAvg 降损最低者预先定位。Q 参与了本地训练。其余均用 V 事后定位，分别追踪 FedAvg 最小 R、本地 R 减 FedAvg 最大者、joint 最小 R、joint 独立响应改善最小者和 joint 相对 FedAvg 判别降损差最小者。不同规则可以选中同一人。
- [PAIRS.csv](PAIRS.csv) 每起点同一指标做 treatment 减 control。val_gain 与 fit_gain 用 control 失真减 treatment 失真，故正值为好。hits、within、stolen、new_to_old 是命中或误判数之差，后缀 pct 是百分点差。stolen 与 new_to_old 越低越好。
- [SUMMARY.csv](SUMMARY.csv) 主表按六起点等权平均各项损失、比例和极值。单起点的损失与响应失真用训练权重，准确率按 V 的张数计。客户数、图像数、方向计数、样本流向是六个起点的合计。不同种子会使用重复图像，合计为验证观察次数，不能当作独立图像数。
- [SCREEN.csv](SCREEN.csv) 主分析 min_val=1，敏感性 min_val=10。A 查本地相对 FedAvg 的判别优势，B 同时检验正确配对下的独立响应与分类，C 查最低和固定客户，D 查与无约束回归的实用差异。B 的 simultaneous wins 行用每个起点四项同时满足的指示量计算，mean 为胜出比例。其余行的 mean 是六起点原始差值平均，up、down 按起点计数。阈值 1e-9 处理平局。两套分析均无重新训练或重新求解。
- [CHECK.csv](CHECK.csv) 五组分别记录部署、原档对照、训练量、数值约束、求解和输入响应分解。训练量每起点只计一次。fallback 表示受约束的候选是否回退 FedAvg。step_ratio 和 shift_ratio 分别是所有 B 联合 Frobenius 范数与相对改变量，分母均为 FedAvg 范数。gram_rel 与 cross_rel 取各块相对误差的最大值，分别检验完整右 Gram 和历史输出投影。regression 无这两项约束。
- [END.csv](END.csv) 按原轨迹因子从 T1 恢复到末端时，与已保存的 QKV 权重、历史输入统计、OAT64 中心和 Full 散布核对。train_loaded 含复原和度量前向，test_loaded 是官方测试图像实际读取数。
- [DIRECTIONS.csv](DIRECTIONS.csv) 补充描述每个候选相对同一客户 FedAvg 的独立响应和竞争降损方向，共 3 × 3 种组合，包含平局。按每个起点和六处合计分别列出。此表不参与预设筛查。

## 同一图像上的流向字段

| 字段 | 样本条件 |
| --- | --- |
| hits / within | 在全部已见类 / 仅新类中判对 |
| new_to_old / stolen | 全类别时预测成旧类 / 仅新类能判对且全类别时被旧类抢走。后者是前者的子集 |
| learned | 起点判错、本地判对，所有组共用该分母 |
| learn_lost / learn_kept | learned 中本组分别判错 / 判对 |
| learn_lost_old | learned 中本组预测为旧类 |
| learn_rescued / learn_extra_lost | learned 中，FedAvg 错而本组对 / FedAvg 对而本组错 |
| learn_rescued_old | learn_rescued 中 FedAvg 预测为旧类 |
| local_lost / local_recovered | 本地对本组错 / 本地错本组对 |
| local_lost_inside / local_lost_stolen | local_lost 中仅限新类已判错 / 仅限新类判对却被旧类抢走，两项互斥 |
| local_lost_old | local_lost 中本组预测为旧类，可能与 local_lost_inside 重叠 |
| fed_rescued / fed_new_loss | FedAvg 错本组对 / FedAvg 对本组错，含起点已正确的样本 |
| fed_rescued_old / fed_new_loss_old | 上述两类中，错误方预测为旧类 |
| fed_rescued_local / fed_changed | 本地对、FedAvg 错、本组对 / 与 FedAvg 全类别预测标签不同 |
| start_gain / start_loss | 相对起点从错到对 / 从对到错 |

## 数学量与数值实现

令 $D_k$ 为各客户实际 B 增量，$\bar D$ 为加权平均，$C_k$ 为输入二阶矩在共享 A 上的投影，$P$ 为历史全局 B 的输出空间投影，省略块下标。对每个块用

$$
(I-P)\bar D=U_0 L,\qquad D=P\bar D+U L,\qquad U^\top U=I,\quad PU=0
$$

参数化可行集合。$D^\top D=\bar D^\top\bar D$ 使二次项抵消，客户失真改善即为 $2\langle U-U_0,(I-P)D_k C_k L^\top\rangle_F$，跨 24 块求和。mean 使用给定样本权重的极分解解，joint 在 10 维客户单纯形上最小化所有块的加权改善上界。部署后检查原问题可行性及最优间隙。拟合端最低改善有数值证书也不能保证验证集或判别损失改善。

CLIENTS 的 error_fit 是正确配对的支持集压缩统计上的失真，error_val 是共同起点 V 层输入的未压缩投影统计上的失真。gain 为同一输入度量下原 FP32 FedAvg 失真减本组失真。仅五个共享候选计算上述量。dual 是该客户在求解器目标中的系数，打乱组的系数对应错配求解。q_gain 是预先定位用的 Q 降损。vs_fed、vs_local 分别是本组 R 减相应参考的 R。

CHECK 的 train、valid 前缀分别表示上述两套输入。signal 是客户更新与输入统计交叉矩提供的配对项，cost 是相对精确均值的改动代价。两者之差等于 fp64_base 减 weighted。gain 的基准为实际部署值。projected_upper 是固定历史投影、放松谱和最弱客户约束时的加权平均改善上界，unrestricted_upper 还放松了历史投影。打乱组的 upper、gap、candidate_min 和 candidate_mean 属于错配目标，不能直接与真实配对评估混用。

## 复算与复现

在此目录执行下面的命令，使用 Python 3.10 以上标准库即可从三个公开输入表重新生成六个汇总表并校验配对、守恒、误差和筛查。

~~~sh
python3 summarize.py
~~~

额外运行 `python3 diagnose.py` 可复算响应与判别方向的交叉计数。加 `--figure` 以 Matplotlib 生成报告内散点图。图中保留每个客户的原始差值，共用坐标范围。位于坐标轴附近的点可能重合，精确计数见表。

另有六组原始分片时可用以下方式导入，建议将输出设到新的目录。

~~~sh
python3 summarize.py --raw /path/to/raw --output /path/to/output
~~~

训练复现需已有 ImageNet-R、预训练权重、原始任务清单、等谱两条轨迹及其依赖环境。使用 [start.sh](start.sh) 作为独立目录中的启动器，ROUND_ARCHIVE 和 MIRROR 分别指向[上一轮训练代码](../one_round_20261213/)和[读出代码](../spectral_readout_20261212/)，将上轮的 CLIENTS.csv 置为 reference.csv。SOURCE_ARCHIVE、ARCHIVED_PYTHONPATH、PYTHON_BIN 指向存档的原工程和环境，BASE0、BASE1 为各自 T1 来源，PATH2、PATH3 为后续等谱因子与末次检查点所在目录，PREVIOUS 为原队列锁所在目录。入口 [main.py](main.py) 复用原训练逻辑并在客户端复位前抓取端点，[compare.py](compare.py) 调用 [aggregate.py](aggregate.py) 生成五组候选，[score.py](score.py) 在内存中配对验证样本。公开包只含代码与汇总表，不上传模型、每个样本的预测、客户端矩阵、原始数据和环境凭据。
