# 在相同新类准确率下比较旧类保持

[冻结协议](PROTOCOL_ZH.md) · [结果分析](RESULTS_ZH.md) · [逐阶段数据](PER_STAGE.csv) · [研发判定](GATE.csv)

[中途停止说明](STOP_ZH.md)

## 复算公开表格

在包含相邻报告的完整仓库里进入本目录，以 Python 3.10 以上运行。只有最后一项需要 Matplotlib 和 NumPy。

~~~sh
python3 -B close.py
python3 -B figure.py
~~~

设置 `VERIFY_ARCHIVE_ONLY=1` 时，summarize.py 只复核 seed 2 的原始读出、插值系数和全部差值，不写表。正式汇总时请保持未设置。

## 数据与指标

- [TRAINING.csv](TRAINING.csv) 收录本次四条轨迹的 T1 恢复、26 次后续完整阶段重载、训练访问量和实际任务更新范数。T1 的步数和访问数为零，只计新增训练。task_net 汇总 24 个实际权重增量。factor_bytes 是本地补档文件大小，不能用作通信量。
- [PER_MATRIX.csv](PER_MATRIX.csv) 以种子、倍率、阶段、轮、层、Q/V 和度量为索引记录自身项、交叉项和聚合项。[PER_ROUND.csv](PER_ROUND.csv) 先汇总同轮各块再算比例。history 采用该任务起点未归一化的历史 Gram，weight 在实际权重空间计算。不同轨迹的基与历史会演化，不能从绝对量作跨轨迹因果推断。[分解实现](../plasticity_aggregation_20261208/run.py)
- [PER_STAGE.csv](PER_STAGE.csv) 含完整的 2 个种子 × 4 条轨迹 × 10 阶段。既有 6 条来自[历史统计审计](../sync_compatibility_20261215/PER_STAGE.csv)的 actual 记录，逐项与[基底配对](../rrs_spectrum_replication_20261207/PER_STAGE.csv)及[原缩步数据](../plasticity_aggregation_20261208/PER_STAGE.csv)核对，其余 2 条取自 TRAINING。seed 1 在 [PREFIX_STAGE.csv](PREFIX_STAGE.csv) 单列 T1–T5。n 表示分母，hits 表示正确数。old_to_new 和 new_to_old 是预测落到另一组的所有误判数。within 表示只保留真实所属组的候选。lost 只计组内正确后输给另一组的样本。旧类和新类准确率按各自分母计算，contribution 两列均按全体测试样本数计算，相加得该阶段全已见准确率。百分数使用后缀 _pct。
- [SUMMARY.csv](SUMMARY.csv) 只列实测轨迹。all_seen 为去除相同起点的 T2–T10 AIA，aia10 包含 T1，last 为 T10。其余按 T2–T10 各期百分数等权平均。half、three_quarters、adamw 对应 0.5、0.75、1 倍适配器学习率，equal 对应原逐步等谱。[DIRECT.csv](DIRECT.csv) 是等谱逐阶段减各实测 AdamW。[SEGMENTS.csv](SEGMENTS.csv) 不用于选择训练切换点。
- [MATCH.csv](MATCH.csv) 按种子匹配 T2–T10 平均新类率。adjacent 为事前规定的相邻实测点线性插值。envelope 从所有实测点及两两连线中选新类率不低于等谱、旧类率最高的参照，作为保守性检查。selected=1 表示对等谱最不利的旧类参照，observed=1 表示直接采用实测点，right_weight 为右端系数，d_ 表示等谱减参照，单位是百分点。无覆盖时保留边界，差值留空。插值只描述已观测的成绩。[GATE.csv](GATE.csv) 明确标出三种子未判定。
- [MATCH_STAGE.csv](MATCH_STAGE.csv) 在各期单独重算匹配。[SUPPORT.csv](SUPPORT.csv) 列出覆盖数、直接比较实测点的期数、旧类胜出期数及仅在可比阶段中的平均差值。逐阶段匹配与整条轨迹匹配为不同统计量，不能将阶段作为独立种子。

## 训练与离线复核

图像、预训练权重和训练存档需按原许可准备。[训练入口](start.sh) 使用物理 GPU7。BASE0 与 BASE1 为只读的两份起点，PYTHON_BIN 与 ARCHIVED_PYTHONPATH 为原训练环境，SCALED 指向原缩步训练目录，含 code/research、等谱和客户端训练模块。将本目录的 driver.py、worker.py、start.sh 与原先的 reports/plasticity_aggregation_20261208/run.py 放入独立运行目录，后者保留仓库内相对路径。将 rrs_spectrum_replication_20261207/PER_STAGE.csv 作为 reference.csv。先检查存储、时限和授权。编号 0、1 为 seed 0，2、3 为 seed 1，偶数为 0.5 倍，奇数为 0.75 倍。首次整理时对 close.py 设置 INPUT_DIR，指向含各编号下 stage*.json、round*.json 及顶层 done.*、user_stop.json 的运行目录。stage_complete=0 代表只有轮级记录、未完成阶段评估。

未对新增轨迹做此项复核。完整协议的采集、复核代码保留，运行本次中止版本的复算只需上方两条命令。
