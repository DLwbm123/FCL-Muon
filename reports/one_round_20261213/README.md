# ImageNet-R 一轮聚合验证

[运行前协议](PROTOCOL_ZH.md) · [结果与解释](RESULTS_ZH.md) · [最弱客户端](WORST.csv) · [逐起点三组结果](BY_POINT.csv) · [逐起点配对](PAIRS.csv) · [逐客户端原始量](CLIENTS.csv) · [筛查条件](SCREEN.csv)

## 读表

每个起点有 10 个模拟客户端，slot 从 0 开始，只在同一种子、同一阶段的三组间配对。rrs 是原基，average 最大化样本加权平均预测降损，floor 最大化最小相对预测降损。三组均使用客户端逐步等谱写入。min_val 等于 1 是主分析，等于 10 是固定选基和训练后仅在分析时筛选验证样本至少 10 张的客户端。筛选后重新计算最弱者，加权平均在保留的客户端内重新归一化。

| 表 | 单位和关键字段 |
| --- | --- |
| [WORST](WORST.csv) | 每组事前相对预测最低者及其实际相对排名，实际原始与相对最弱者，以及固定原 RRS 预测最弱者在各组下的 U、J、R。同一行中三类位置可能不同。 |
| [CLIENTS](CLIENTS.csv) | 每客户端一行。fit、query、val 互斥。weight 是按 fit+query 计算的聚合权重。B、C、L、U 分别为池内放宽上界、选中基底内上界、本地自身预测收益和聚合后预测收益。J 为实际写入虚拟步的独立验证降损，R 为正式一轮聚合的独立验证降损。before、virtual、round 记录平均损失及验证命中数。energy 是查询梯度在原基或候选池内的平方范数占比。 |
| [BY_POINT](BY_POINT.csv) | 每组每起点一行。大写 U、J、R 为原始降损，小写 u、j、r 除以同一客户的 B。minimum 与 slot 为该量的最低值和位置。UR 评估原始预测和真实收益，ur 评估相对收益。predicted_worst_rank 是预测最弱者按实测从小到大排序的名次。百分比按所有入选 V 样本计。 |
| [CHANGES](CHANGES.csv) | 同一客户端的 treatment 减 control。正的 R 差值说明相对对照少损失，R 本身仍可能为负。hits、within、new_to_old 为计数的变化。 |
| [PAIRS](PAIRS.csv) | 在同一起点配对。R_minimum 是两组各自最低原始收益之差，r_minimum 是最低相对收益之差。base_u_R 是先在对照组找相对预测最低者，再看该客户的原始实际收益差。new_u_R 使用处理组预测最弱者。base_R_R 为对照组事后原始最弱者的差值，仅作描述。 |
| [SCREEN](SCREEN.csv) | 六起点等权汇总。up、down 按起点计数，UR_agreement 只在客户内预测和实测变化均非平局时计符号一致率。UR_rho 合并各起点后求秩相关，UR_mean_rho 对每个起点的秩相关取均值。pass 是针对该对照的预设条件，主判断要求 floor 对两个对照同时通过。 |
| [LAYERS](LAYERS.csv) | 每层候选数含原基，pick 为 0 表示原基，rotation_deg 是角度绝对值。historical_ratio、current_ratio 相对于原基。 |
| [CHECK](CHECK.csv) | 每组的约束、最优状态和真实优化步。n 为十个客户端本地步数之和。每步包含 24 次 Q/V 矩阵写入。risk_ratio 仅约束预测的聚合虚拟步。 |
| [END](END.csv) | 按原等谱因子回放到末端与原存档核对，统计对照与训练分支分离。test_loaded 为官方测试图像读取数。 |

收益单位为自然对数损失降幅。变化方向以正为好，新错判成旧的计数和比例则以低为好。U 由 Q 上的一阶近似给出，J 和 R 均在 V 上测量，二者共有一个在本阶段开始时固定的判别头。R 对应多次本地步，不受单步上界约束。

## 复核与复现

在本目录使用 Python 3.11 或更高版本执行以下命令，可从四个原始汇总表重新生成逐起点、配对和筛查结果。无需 GPU、原始样本或模型。

~~~sh
python3 summarize.py
~~~

完整复现实验另需获得原 ImageNet-R 划分与数据、预训练模型、已验证的 T1 状态及两条等谱轨迹的阶段因子和最终状态。沿用仓库已有的 [等谱训练器](../adamw_equal_spectrum_20261207/run.py)、[统计回放工具](../spectral_readout_20261212/) 和对应的冻结环境。数据、模型、逐样本输出、梯度及机器路径均不在报告中分发。

1. 在空工作目录放入 start.sh、run.py、choice.py、predict.py。环境变量 MIRROR 指向已有统计回放工具目录，SOURCE_ARCHIVE 和 ARCHIVED_PYTHONPATH 提供对应版本的项目源码与依赖，PYTHON_BIN 指向实验 Python 解释器。BASE0、BASE1 分别指向原 T1 实验根目录，PATH2、PATH3 分别指向两条等谱轨迹的因子与阶段记录目录。PREVIOUS 提供原队列的只读互斥锁。输入目录使用原冻结实验的身份校验与路径布局。
2. 使用与原档案相同的确定性 PyTorch 环境与物理 GPU 7，运行 bash start.sh。启动器创建独立时钟，复用原时钟重试，不能重置预算。run.log 记录进度。每个起点三组分别结束一轮后释放其更新，再按归档因子复原下一阶段。未保存实测更新。
3. 将工作目录的 clients、layers、check、end 四类小型 CSV 放入单独的输入目录，在本报告目录执行 python3 summarize.py INPUT_DIR。该步骤会重新合并原始汇总并校验配对、预算和档案一致性。文件中的模拟客户端位置仅用于本实验内配对。
