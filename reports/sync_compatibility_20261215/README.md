# 同步协议下的历史统计和跨客户端迁移

[方法定义](METHOD_ZH.md) · [预先写下的检验](PROTOCOL_ZH.md) · [结果与范围](RESULTS_ZH.md)

## 从计数复算

在代码库本目录运行下列命令。前三行用 Python 3.10 以上标准库。图使用 matplotlib。

```sh
python3 -B prepare.py
python3 -B summarize.py
python3 -B contrasts.py
python3 -B figure.py
```

[prepare.py](prepare.py) 从同一提交下的 [基底配对](../rrs_spectrum_replication_20261207/PER_STAGE.csv)、[缩步](../plasticity_aggregation_20261208/PER_STAGE.csv)、[跨数据集](../late_pairs_20261212/PER_STAGE.csv)、[旧统计重算](../equal_headroom_20261213/PER_STAGE.csv) 和 [V0](../oat_backfill_20261201/PER_STAGE.csv) 取出原始计数，生成 [control.csv](control.csv)。[summarize.py](summarize.py) 重新读取上述原始表和以下五张计数表，再计算差值、跨种子均值、四格分解和预设判据。

| 输入 | 内容 |
|---|---|
| [CHECKS.csv](CHECKS.csv) | 每条轨迹的来源、阶段核验、对照折最大数值差、原始图像前向计数及终态 QKV 最大绝对差。缓存行不做终态权重比较，空值不等于零 |
| [PER_STAGE.csv](PER_STAGE.csv) | 全已见准确率的分母与命中，按真实旧类、新类切分的正确数、组内正确数、跨组误判和相对实际读出的逐图得失总数 |
| [DRIFT.csv](DRIFT.csv) | 从上一阶段重算中心出发，旧类真实漂移与当步预测误差。仅用于独立诊断 |
| [CLIENTS.csv](CLIENTS.csv) | 真实客户留出折的样本量、类别数、漂移和残差平方和。slot 是原划分内的匿名编号 |
| [FOLDS.csv](FOLDS.csv) | 每个阶段的完整十折预测汇总。client 是实际分配，random 只保留人数，within_class 还保留类别直方图。两类随机分配各 16 次，每次每张图恰好留出一次 |

## 结果字段

- [READOUT.csv](READOUT.csv) 与 [READOUT_MEAN.csv](READOUT_MEAN.csv) 为逐种子和跨种子读出，百分数单位。actual、center、scatter、joint 依次对应 00、10、01、11。另列 full，将递推中心切换为等权回归，沿用相同的 Full 散布。aia2 对 T2–T10 等权，aia10 含 T1，last 为 T10。old 和 new 分别用真实组内样本数作分母、全部已见类作候选。within 限制候选集合。contribution 取对应样本命中数除以当期总样本数，两列相加得到 aia2。
- [PAIRED.csv](PAIRED.csv) 为同一数据、基底和读出条件下等谱减普通 AdamW，单位为百分点。[INTERACTION.csv](INTERACTION.csv) 给出两种基底的等谱收益、两者之差以及替换统计前后差值。H_center 和 H_scatter 是两个顺序的平均边际变化，允许为负。[STEP_MATCH.csv](STEP_MATCH.csv) 仅为 seed 2 两条缩步轨迹之间的成绩插值。
- [CONTRASTS.csv](CONTRASTS.csv) 是完成主配对后补充的描述性拆分。[contrasts.py](contrasts.py) 从原始命中数按分数复算 T2–T10 差值。`basis_given_*` 为固定更新策略时 RRS 减 PCA，`update_given_*` 为固定基底策略时等谱减 AdamW。`new_lost_to_other` 只计新类内部正确、加入旧类后错到旧类的比例差，分母为真实新类数。旧类同理。四种差值均按阶段和种子等权，程序以两种相减顺序复核主交互。此表不增加判据。
- [ERROR_STAGE.csv](ERROR_STAGE.csv)、[ERROR.csv](ERROR.csv)、[ERROR_MEAN.csv](ERROR_MEAN.csv) 给出逐阶段、逐种子、跨种子诊断，[ERROR_PAIRED.csv](ERROR_PAIRED.csv) 为等谱减普通 AdamW。old_ratio 对真实旧类中心求残差平方和与漂移平方和之比。client_ratio、random_ratio 和 conditional_ratio 对当期样本做相同的比值。这里的回归预测每张图像的特征变化，不预测标签。每期先汇总该期所有图像才计算比值。macro_client_ratio 另外按客户等权。P 为 client_ratio 减 random_ratio，Q 为 client_ratio 减 conditional_ratio。负值表示真实分组误差更小。误差比不是准确率。
- [GATE.csv](GATE.csv) 采用协议指定的条件。H 行同时要求均值至少达到给定幅度和三个种子同方向。P、Q 行的 favorable_seeds 同时检查原代价为正、代价减小、真实留出误差比减小。Q 单列，作用是区分超过类别构成的差异，不能单独代替 P。

## 从已有因子前向

[worker.py](worker.py) 读取同一预训练模型、同一客户端清单和已合并 T1，按原顺序装入每一期归档因子。训练实现见 [原配对入口](../rrs_spectrum_replication_20261207/run.py)。两条 RRS AdamW 的 V0 缓存已经有成对特征，直接提取相同字段。每阶段先产生真实更新后的统计状态，然后做当期客户留出和特权评估。实际状态从不引用重算统计。为减少重复解码，进程内可复用经过原缩放的 8 位像素，首次读入逐图检查还原后的张量值。相同数据的路径顺序改变或切换数据时清空。前向次数按送入模型的图像数统计。

[fitcheck.py](fitcheck.py) 在固定编码器前后对当期配对图像做十折预测。每个拟合折仅使用其他九个分组，按原 ESS 规则从 12、48、192、768、无穷大中选择带宽。上一阶段的实际 Full 状态是固定参考。等权诊断采用相同岭回归。以 FP64 直接计算各训练补集的一、二阶矩，检查真实第一折与原实现的独立求解结果。诊断没有使用低精度客户端数据包的舍入。分组复用相同的原始训练划分，编码器和历史状态没有为各折重新训练。

具备原始私有研究存档时，按 [start.sh](start.sh) 设置源路径。MIRROR 对应 [既有读出评估环境](../spectral_readout_20261212)，SOURCE_ARCHIVE 和 PREVIOUS 为原实验和续跑的数字目录。ARCHIVE 对应三种子基底配对存档，SCALED 对应缩步配对存档。BASE0 到 BASE2 是三个原始 ImageNet-R T1 根，REF1 是 CIFAR-100 T1 根。CACHE0、CACHE1 为两个旧特征目录。PATH2、PATH3、PATH4 指向三个原始等谱目录，PATH6 指向普通 AdamW seed 2 目录。PYTHON_BIN 和 ARCHIVED_PYTHONPATH 沿用原训练环境。需要同一未修改的旧代码、初始权重、因子、检查点、标签清单和数据，并满足原验证器的资产检查。

在空的专用运行目录放入 control.csv、worker.py、prepare.py、fitcheck.py、limits.py、start.sh，按已授权的设备与存储限制启动 start.sh。进程使用同一 clock.json 和硬截止时间。完成后在本报告目录执行 `python3 -B assemble.py /path/to/completed-directory`，再运行上面的复算命令。公开表格复算不需要上述模型或设备。公开内容不包含原图、逐样本特征、模型、机器登录信息或运行路径。
