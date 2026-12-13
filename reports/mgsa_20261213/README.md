# MGSA 的六个首轮端点

[实验报告](RESULTS_ZH.md) · [执行前协议](PROTOCOL_ZH.md) · [五组及诊断组的逐客户计数](CLIENTS.csv) · [逐客户配对差](CLIENT_PAIRS.csv) · [各项判定](GATE.csv)

本目录复用 [aggregation_20261213](../aggregation_20261213/README.md) 保存的 ImageNet-R 等谱端点，基于 [gain_match_20261213](../gain_match_20261213/README.md) 的两种读出做单轮干预。协议与判据冻结于 `58651e9`，只读运行器为 `0188542`。未使用新的本地更新。每个起点的下一期仍沿用原始轨迹。六个起点等权平均仅用于这次机制检验。

## 复核

在本目录用 Python 3.10+ 和 NumPy 运行。静态图还需 Matplotlib。保持断言开启。前两条命令不需要 GPU、权重、样本或预测文件。

```bash
python3 checks.py
python3 review.py --prior ../gain_match_20261213/CLIENTS.csv --output /tmp/recheck
python3 plot.py
```

- [checks.py](checks.py) 是独立小矩阵和单纯改变新类偏置的反例。真实端点的核验在 [validation.py](validation.py)。后者从客户反馈重组二维系统，复算系数和回退并在可行多边形顶点检查一阶最优性，从逐模式角度复算响应位移，核对同图状态守恒及相同候选的读出。`--prior` 还会逐客户复核 F、W 和 proj 的两种头。
- [review.py](review.py) 调用 [ordering.py](ordering.py) 和 [decompose.py](decompose.py) 生成下列派生表。默认读本目录的八张输入表。若持有只读评估分片，另加 `--raw DIRECTORY` 同时汇入原始表。`--output` 可另指定输出目录。公开记录支持从聚合量复算判定，无法从聚合量重新获得逐图间隔或增量矩阵。
- 若具备原始环境，按[上轮重建说明](../gain_match_20261213/README.md)保留 `PRIOR`、`ENDPOINTS`、`ROUND_ARCHIVE`、`MIRROR`、`SOURCE_ARCHIVE`、`ARCHIVED_PYTHONPATH` 和 `PYTHON_BIN`。额外把 `LAST` 指向上轮含 `probe.py`、`rules.py` 和 `clients_*.csv` 的只读目录。在新的独立目录放入 [start.sh](start.sh)、[trial.py](trial.py)、[criteria.py](criteria.py)、[rotation.py](rotation.py)、[geometry.py](geometry.py)、[feedback.py](feedback.py)。仅在符合授权和协议的环境运行 `bash start.sh`。本次服务端仍按原协议用逐客户张量模拟聚合，未测真实网络通信或安全聚合。
- [trial.py](trial.py) 复用[禁止训练的加载器](../norm_match_20261213/evaluate.py)，不会调用端点来源脚本的训练入口。真实首次前向需要未发布的六组端点、历史、数据与原始划分。原始图像、索引、逐图掩码、特征、模型、客户端更新和私有环境均不对外提供。

## 八张输入表

|文件|单位和内容|
|---|---|
|[CLIENTS.csv](CLIENTS.csv)|起点、读出、候选、客户槽。分母、计数、损失和相对 F 的同图流向|
|[TERMS.csv](TERMS.csv)|每起点、客户、双向或单向记功。权重及 G 的三个独立元素、q 的两个元素|
|[SYSTEM.csv](SYSTEM.csv)|合并后的二维系统、旧侧风险割线、目标数、条件数及探针的得分响应余弦|
|[LOCK.csv](LOCK.csv)|读 V 和测试前锁定的系数、收益预测、实测收益、风险、回退与当次测试读取数|
|[MODES.csv](MODES.csv)|各块有效模式的维数、历史响应比、角度上限、响应平方和、错配余弦|
|[GEOMETRY.csv](GEOMETRY.csv)|起点内总可转比例、退化数、探针相似性、历史和当期 token 数、回归残差|
|[CHECK.csv](CHECK.csv)|每个候选的响应守恒、部署范数、统计重建、归档读出和训练步数检查|
|[END.csv](END.csv)|两条原轨迹 T10 的历史复原误差、训练步数和实际读取数。训练侧读取含恢复历史、统计拟合和留出评估|

## 读表

- `F`、`W`、`common`、`mgsa` 和 `shuffle` 是五组主比较。其余名称见[协议第 4 节](PROTOCOL_ZH.md)。`source` 指确认前建议或被对照的参照，`reuse` 指实际部署张量完全相同时复用的先前候选。`alpha` 和 `beta` 为旋转系数，别与数据划分的 Dirichlet 浓度混淆。`decision` 为 `accepted` 表示采纳，`zero` 或 `empty` 表示零建议或无目标，`gain`、`risk`、`both` 依次表示实际收益、旧侧风险或两项均未通过。未采纳的主臂按 F 计。
- `head=rebuilt` 是主读出。`q_` 是用 P 临时头评价 Q，`temp_` 是用同一临时头评价 V，`v_`、`old_`、`new_` 是用 S 重建头评价 V、旧类测试、新类测试。`head=frozen` 对 Q、V 和测试均用共同起点头，不单列临时头。`weight` 是原 S 占比，用于反馈，准确率按真实分母汇总。`slot` 仅用于每个起点内的配对。
- `n` 是组内样本数，`hits` 是全已见竞争下的正确数，`within` 是只比本组的正确数。`cross` 是判进另一组的错误总数，`stolen=within−hits` 仅包括在本组原本能答对的部分。`gained`、`lost` 是同头相对 F 的新增、丢失命中。`saved` 为从被抢走到命中，`sacrificed` 为从命中到被抢走，`stayed_stolen` 是两者都被抢走。`loss` 是逐图 $\log(1+\sum_{j\in\text{另一组}}\exp(s_j-s_y))$ 的组内均值。
- `q_dual_gain` 和 `q_single_gain` 是客户级、相对 F 的双向与单向 Q 目标减少量，`v_dual_gain` 和 `v_single_gain` 是同 P 头下 V 的诊断。全局 `risk_gain` 是旧风险代理的减少量。`*_pred` 是二维割线预测，`*_gain` 是按真实候选重新前向的实测，均以正数为改善。`min_sd` 含被忽略的自身占位值 1。`max_ec_error`、`max_eh_error` 是对 F 的块级最大相对能量差，`dc_ratio`、`dh_ratio` 是相对 F 响应范数归一的位移。`sv_max_BA` 是 24 块中最大的实际更新奇异值。

## 派生表

|问题|对应数据|
|---|---|
|空间多大、怎么选角|[ROTATION](ROTATION.csv) 汇总每处的分位数与响应。[SELECTION](SELECTION.csv) 对照割线、实测、临时头和正式读出，确认前的候选不会代替部署结果。[BOUNDARY](BOUNDARY.csv) 从合并系统复算满弧处两项边际收益的一半、旧风险约束是否生效与移除所有约束后的统一系数。此项只解释求解结果|
|预报是否兑现|[SIGNALS](SIGNALS.csv) 逐起点四个固定探针的实际预测量与结果。[ORDERING](ORDERING.csv) 列各起点排序、符号、平局。[PREDICTION](PREDICTION.csv) 等权汇总有可比对的起点。`fixed` 含 W，`rotation` 只看三个旋转。`v_target_net` 是救回数减全部新增丢失数再除 V 样本数，乘 100|
|客户差异|[CLIENT_PAIRS](CLIENT_PAIRS.csv) 各候选相对 F 的逐客户同图差，`*_pp` 为百分点。[CLIENT_ORDER](CLIENT_ORDER.csv) 每个客户内的四点预测和实际排序，平局及小分母单列|
|各候选表现|[BY_POINT](BY_POINT.csv) 和 [SUMMARY](SUMMARY.csv) 列绝对准确率、跨组错误、被抢走率与计数。[PAIRS](PAIRS.csv) 和 [EFFECTS](EFFECTS.csv) 列候选减参照的差、两侧同时下降次数。各起点内先数图再求率，聚合率等权平均，计数直接相加|
|错误去向|[FLOWS](FLOWS.csv) 和 [FLOW_TOTALS](FLOW_TOTALS.csv) 是同图三状态转移和总数。H 为命中，J 为被抢走，I 为组内错分。`net_saved` 等于 J→H 减 H→J，`net_other_hits` 等于 I→H 减 H→I，二者之和为净命中。被抢走数下降还包含 J→I 减 I→J。总数含不同起点重复出现的图|
|最终判定|[GATE](GATE.csv) 按[冻结规则](criteria.py)逐项给值和通过标志。`effect`、`prediction` 和 `advance` 是联合条件，没有单个数值。所有辅助分析均不参与判定|
