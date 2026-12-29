# 五轮累计回归的同轨迹诊断

[判据和数据协议](PROTOCOL_ZH.md) · [结果](RESULTS_ZH.md) · [逐起点比较](STAGES.csv) · [各候选汇总](ARMS.csv) · [首轮改对图次的去向](RETENTION.csv)

## 直接复算

使用 Python 3.10 以上标准库。在本目录运行 `python3 -B summarize.py`。程序读取 records 里的 9 份起点汇总、3 份历史校验和完整结束标志，以及前一项[末轮诊断](../decision_20261229/records)的对应记录。它检查 FF 和 Last 与上次相同划分的逐客户端计数、实际访问预算、逐轮与一次性累计求解的一致性、候选几何误差、Q 的选档、首轮纠错子集和测试读图数，再写出四份 CSV 和 SUMMARY.json。公开表中的计数可以核对判据。重建模型与复核逐图结果另需已授权的本地输入。

- FF 为实际 FedAvg 任务末端点，FW 在其上累加所有五轮回归差值。Early 仅前两轮，Late 仅后三轮，Last 仅第五轮。所有候选的本地训练轨迹相同。
- Norm 将 FF 方向放大或缩小至 FW 的实际长度。G125、G150、G200 分别是 FF 的 1.25、1.5、2 倍。Cal 取 Q 上新类命中数最接近 FW 的档位，平局取较小倍数。Cal 引用已评估候选的记录。四个 X 使用错配后的垂直方向，均与 FW 保持对 FF 的投影和总长度。
- FLOWS.csv 对每个候选给出 FF 到该候选的同图三态转移，分别在 Q 和 V 汇总。H 为全类正确，J 为新类内正确且全类错误，I 为新类内也错误。两字母的第一位是 FF，第二位是候选。direct 为 JH 减 HJ，total 再加 IH 减 HI，within 为组内正确数变化。分母为该起点该子集的全部图次。ARMS.csv 汇总原始图次，百分点按九个起点等权，四组置换仅作同一起点上的重复对照。
- STAGES.csv 的 FW_minus_X_pp 为 V 上直接竞争净增率的配对差。FW_minus_Norm_pp 和 FW_minus_Cal_pp 为新图总准确率配对差。Q_match_error 是选定对照的 Q 命中数减 FW 的 Q 命中数。rho 是五轮差值向量之和的平方范数除以五个平方范数之和。early_energy_pct 是前两轮平方范数之和的占比。
- RETENTION.csv 先选首轮 F 为 J、首轮 W 为 H 的图。对该子集再次按任务末 FF 与 FW 计数。FW_recovered 同时含 JH 和 IH。首轮候选只在五轮训练结束后回填判别头，均未进入训练。

## 在授权环境复现

本目录基于前次研究提交 69f70c1。沿用[上一诊断的环境和归档要求](../decision_20261229/README.md)。另建空运行目录，并将以下源码平放在其中。

1. 本目录的 driver.py、geometry.py 与 PROTOCOL_ZH.md。
2. [末轮诊断](../decision_20261229)的 worker.py、limits.py、batch.py。复制该报告 records/point_{seed}_{stage}.json 并在运行目录按 ref_{seed}_{stage}.json 命名，供运行时比对。
3. [输入加权研究](../input_equal_20261216)的 engine.py 和 steps.py、[完整回归](../rounds_20261214)的 matrix.py、[聚合对照](../aggregation_20261213)的 compare.py 和 aggregate.py。

使用指定的单张 GPU 和已授权的本地数据、权重、T1、逐期因子与末期状态。按照前项诊断设置 COHORT_ROOT、归档映射、单卡可见性、确定性计算、临时目录与缓存。新运行先记录磁盘基线并写 clock.json，包含 UNIX 秒单位 started 和 deadline 以及字节单位 cap。在运行目录执行 `python -B batch.py`。独立监督程序限制时间和存储，同一实验重试共用时钟。程序按起点保留聚合因子供中断恢复，检查点和临时缓存不随报告发布。只有全部 9 个点和 3 个历史终点校验通过且存在 complete.json 时才视为完成。
