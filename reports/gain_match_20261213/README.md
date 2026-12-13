# 六个首轮端点的新类匹配和旧类保持

[结果与结论](RESULTS_ZH.md) · [执行前协议](PROTOCOL_ZH.md) · [逐客户原始计数](CLIENTS.csv) · [逐客户配对差](CLIENT_PAIRS.csv) · [主判定](GATE.csv)

目标是判断在新类收益相近时，普通加权回归能否比沿 FedAvg 方向调整步长保留更多旧类。六处分别来自 ImageNet-R 等谱 seed 0、1 的 T2、T5、T10 首轮。所有点共用[首轮保存的客户端增量](../aggregation_20261213/README.md)，干预后回到历史轨迹。每个候选包含 24 块 Q/V 增量。没有追加训练，结果只描述单轮干预。

## 复算与审计

在本目录运行。第一条用 Python 3.10+ 标准库从四张输入表重算所有派生表。第二条连同[上次范数对照](../norm_match_20261213/README.md)核对冻结头。第三条用 Matplotlib 绘制两张静态图。

```bash
python3 review.py
python3 review.py --prior ../norm_match_20261213/CLIENTS.csv --output /tmp/recomputed
python3 plot.py
```

- [rules.py](rules.py) 固定初始步长、中点条件、平局处理和联合判据。[audit.py](audit.py) 从 Q 的命中和几何量独立回放选档，逐客户检查分母、同图流向和参考命中。[review.py](review.py) 计算精确计数、差值、交点和判定。请保持 Python 的断言开启。
- 有只读评估分片时用 `python3 review.py --raw DIRECTORY` 汇入四张表。只发布客户级计数和指标。公开表格能复算这些结论，重新前向需要未公开的端点、原始划分、图像、因子和环境。
- 重新前向时在空的独立目录放入 [probe.py](probe.py)、[rules.py](rules.py)、[start.sh](start.sh)。沿用[上轮环境变量](../norm_match_20261213/README.md)，额外将 `PRIOR` 指向上一轮只读运行目录，其中包含 `evaluate.py`、`design.py` 和对应的 `clients_*.csv`。保留 `ENDPOINTS`、`ROUND_ARCHIVE`、`MIRROR`、`SOURCE_ARCHIVE`、`ARCHIVED_PYTHONPATH`、`PYTHON_BIN`，按冻结的设备和资源限制执行 `bash start.sh`。载入器禁用客户端训练和优化路径，缺档即报错。
- [上轮的只读运行器](../norm_match_20261213/evaluate.py) 复原历史，校验原始 FedAvg 和回归，再评估各候选。两种读出共用同一批当前特征。[统计头重建](../spectral_readout_20261212/measure.py) 用 OAT64 迁移旧中心，Full 的 rank64 统计包更新散布。校准时仅由 P 建头，在 Q 上选步长。最终重建头用 P∪Q，冻结头用上轮共同起点的分类参数。两种头各自在接触本起点 V 与测试输入前锁定选择。

## 四张输入表

| 文件 | 记录单位 | 关键字段 |
| --- | --- | --- |
| [CLIENTS.csv](CLIENTS.csv) | seed、stage、head、arm、slot | 每个候选在 Q、V、旧类测试、新类测试的计数和损失。同一客户的比对使用相同图像 |
| [LOCK.csv](LOCK.csv) | 起点与候选 | 校准阶段写入的两头 Q 命中、分母、选档与当前分支测试读取数。行序保留实际搜索次序 |
| [CHECK.csv](CHECK.csv) | 起点与候选 | 选基复原误差、增量几何、回归残差、建头样本数与最小类大小、新中心误差、旧中心平均移动距离、与上轮冻结读出的最大损失误差 |
| [END.csv](END.csv) | 每条历史轨迹 | T10 复原误差、训练步数及实际输入读取数。训练侧读取包含恢复历史、拟合统计和验证 |

`arm` 的完整定义见[协议第 2 节](PROTOCOL_ZH.md)。记 $F$ 为原 FedAvg，$W$ 为普通加权回归，$a$ 为回归在 $F$ 上的平行系数，$U=W-aF$。只有真实 FedAvg 步长档填写 `scale`。原始五档是 `F1`、`F125`、`F150`、`F200`、`Fs`，末档总范数与 W 相同。仅在预定条件下增加 `mid1`、`mid2`，不同起点的中点数值可能不同。投影 `proj` 为 $aF$，反转 `flip` 为 $aF-U$，`shuffle` 保持 $a$ 与正交分量长度并打乱本地更新和输入统计的配对。所有层共用一次固定循环错配。`start` 是同头的零更新。

`head` 取 `rebuilt` 或 `frozen`。`selected` 为该头按 Q 选定的档位，`primary` 为重建头所选档位。若同档并列，按实际系数从小到大裁决。`slot` 仅用于本起点内的横向配对。`fit` 和 `query` 记录 P、Q 的大小，`weight` 为该客户在 P∪Q 的样本占比。

四个字段前缀 `q_`、`v_`、`old_`、`new_` 分别表示 Q、V、旧类测试、新类测试。每组 `n` 是样本数，`hits` 是全已见类别共同竞争的正确数，`within` 为只与本组竞争的正确数，`cross` 为预测落入另一组的数量，`stolen` 为本组内正确但被另一组抢走的数量，等于 `within − hits`。`kept` 是起点与候选均命中的数量。`loss` 是另一组全部类别对真类的平均竞争损失，逐图为 $\log(1+\sum_{j\in\mathrm{other}}\exp(\ell_j-\ell_y))$。`R` 是同头零更新损失减候选损失，正值表示改善。

`start`、`fed`、`match`、`W` 接 `_gained` 或 `_lost` 时，记录当前候选相对对应参照在同一批图上的新增命中或丢失。例如 `old_W_lost` 是回归命中、当前候选漏掉的旧类图数。冻结头的 `learned` 只统计 V 上起点错、本地端点对的图，`missing` 表示其中原 FedAvg 未保住的数量。各候选相对原 FedAvg 的救回数为 `rescued`、额外丢失数为 `extra_lost`。最终保留 `learned_kept = learned − missing + rescued − extra_lost`。重建头留空，避免把重建分类器带来的变化记成本地学习。

## 派生表

| 文件 | 解读方式 |
| --- | --- |
| [BY_POINT.csv](BY_POINT.csv) | 各起点、读出与候选的原始命中、准确率、保留率、最低客户降损以及对应槽位和 V 样本数 |
| [MATCH.csv](MATCH.csv) | 每处 W 减 Q 选档。own 为各自校准，primary 是冻结头套用重建头步长的对照。location 表示网格中是否有精确命中或包围，W_above / W_below 表示超出全部实测档的范围 |
| [CLIENT_PAIRS.csv](CLIENT_PAIRS.csv) | 两头各自 W 相对该头选档的客户差值。含每组的实际分母、双方命中、W 新增和丢失数。within、cross、stolen 和 kept 是计数差，acc 是百分点差 |
| [PAIRS.csv](PAIRS.csv) | 每个起点 W 减所有其他实测候选。gained 和 lost 均从 W 视角计数，hits 为净命中差。old_kept_diff 和 old_recovered_diff 分别是起点就答对及起点答错的旧图上的净命中差，两者之和为 old_hits |
| [SUMMARY.csv](SUMMARY.csv) | 六处等权均值，另按 seed 与阶段分组。matched 是各自 Q 选档，primary_match 是沿用重建头的冻结头对照。learned 等五项为计数之和 |
| [EFFECTS.csv](EFFECTS.csv) | 与 SUMMARY 相同的分组，方向为 W 减行内候选。计数按组累加，positive、negative 计正负起点数 |
| [INTERSECTIONS.csv](INTERSECTIONS.csv) | 实测系数相邻区间全列出，未包围为 none，平台列两端，共享端点按区间重复列出。right_weight 为右端混合概率。差值为 W 减混合期望，不外推，不参与判定 |
| [GATE.csv](GATE.csv) | 只有 primary_test=1 是主检验。matched 检验 V 匹配，old_new_thresholds 检验旧类幅度、胜场和新类下限，overall_positive 比较原 FedAvg，direction_pass 使用同一套冻结头本地新增命中计数。joint 为四项同时成立 |

准确率为百分数，差值为百分点。每个起点内按各组图像数算准确率，随后对起点等权平均。全已见类 `all_seen` 只合并新旧两组测试计数，`balanced` 为两组准确率等权。`v_R` 用支持集样本权重汇总，`v_min_R` 是该候选最小的客户降损，客户身份可变。跨起点的计数和不代表独立图片数。

旧类主指标为 `old_acc`。`old_retention` 以本轮零更新已命中的旧图为分母，记录这些图中仍命中的百分比。另将保留的命中及后来纠正的命中都除以全部旧图数，得到 `old_kept_pct`、`old_recovered_pct`，两者相加等于 `old_acc`。这项分解只解释计数来源，未增设判据。
