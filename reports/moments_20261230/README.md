# 用历史矩校正旧类分数逆回归

[结论](RESULTS_ZH.md) · [公式与判定](PROTOCOL_ZH.md) · [汇总](SUMMARY.csv) · [逐路径](SEEDS.csv) · [阶段计数](STAGES.csv) · [数值校验](FIT.csv)

## 复算

保留相邻的 [sequence_20261230](../sequence_20261230/README.md) 结果目录。在本目录用 Python 3.10 或更新版本执行 `python3 -B summarize.py`。只需要标准库。它读取 30 份逐期汇总、种子末状态和前次公共参照，检查访问边界、基线一致、同一端点各读出的新类命中和分组计数相同，重算主表与控制。逐图预测在运行期间核验，公开计数不包含逐图信息。

端点 FF 为每轮训练实际反馈的平均聚合，FW 为同一轨迹的回归部署端点。target 使用历史类内和类间二阶矩，source 用当前残差矩，scaled 只改迹，perm 打乱历史坐标，within 省略类间项。client、class 和 shuffle 是前向估计下的分组与错配控制。cell、raw、client_direct、class_direct、shuffled、identity、shift、newmean 使用原直接回归或其消融。两个端点各自的 cell 是该端点的比较基准。

每个种子先按 T2–T10 各期等权，再按三种子等权。acc 是全部已见类别共同竞争的原始 AIA，aia10 含 T1，final 为 T10，late_old 是 T8–T10 的旧类净准确率。shared_keep 的分母是上期 FF 判对集合，joint_gap 是两种部署相对它们上期共同答对集合的保持率差。risk_ratio 为旧条件分数误差除未经校正的上期头作用于当期特征的误差。flip、win、loss 是相对同端点 cell 的旧类变化次数。FIT 仅报告新增矩的预计载荷和跨端合并对照的附加格式，未包含其余消息和传输开销。

## 在有训练授权和数据的环境里运行

复用上述 sequence 实验的运行环境及同版本的所有依赖，保留其完整私有训练因子和聚合收据。将其 driver.py 另存为 sequence.py，保持同一 contrast.py，在独立目录放入本次 driver.py 和 target.py。SEQUENCE_ROOT 指向此前完整计算的只读结果目录，COHORT_ROOT 及学习时钟、缓存、日志和控制文件都指向新目录。沿用原来的单 GPU 限制、脱机环境、独立计时与磁盘监督器，执行 `python -B batch.py`。禁止用结果目录作为新的输出目录。

本次不做优化器更新，逐期按旧因子和同一预训练骨干重建 FF，固定后才评估开发图。上一期 FF 的开发评分只存在于评估函数中，用于度量拟合误差和原决策变化，不输入当前方法。只公开聚合记录和代码，不含原图、原始逐图分数、预训练或适配权重。

## 追加的客户端集中度描述

运行 `python3 -B concentration.py`，从 CONCENTRATION.json 中按类聚合并去除客户端及类别标识的训练频次摘要重算有效端数，复核每期图数、单例和非空组数。统计摘要按图数等字段排序，不保留类索引或样本信息。counts 函数重建每个端类组合留下的训练数。单例保留，其余按与原拆分相同的确定性规则计算数量，所以随机抽取哪几张图不影响频次。该分析未改变预定判据。
