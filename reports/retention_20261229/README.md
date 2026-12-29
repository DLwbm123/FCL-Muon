# 任务末读出与旧知识保持

[运行前设计](PROTOCOL_ZH.md) · [实测结果](RESULTS_ZH.md) · [逐点配对](PAIRED.csv) · [原始汇总](COUNTS.csv) · [同收益曲线](CROSSINGS.csv) · [逐候选测量](ARMS.csv)

## 如何复核

在本目录运行 `python3 -B summarize.py`。仅需 Python 3.10 以上标准库、records 内的记录及[第一阶段](../accumulation_20261229/records)公开的起点记录。复算包括前期起点正确数、旧图保留和纠错恒等式、各组分母、配对得失、Q 选档、累计聚合精度、旧类分届加总、官方样本访问量和完整历史校验。

- PAIRED.csv 每行是一次 t→t+1。cal、beta 是锁定的 FedAvg 档位，q_gap 为 Q 上 FW 减 Cal 的命中数。FW_gain、Cal_gain 为相对原 FF 的新类 V 准确率差。各数据组的无后缀列为 FW 相对 Cal 的准确率差，_kept 为原正确样本的保持率差，_within 为在本组类别内部分类的准确率差，_cross 为预测到另一组的比例差。_lost 和 _recovered 分母为所有旧图。比率差均用百分点。_initial、_kept_diff、_fixed_diff、_hits_diff 为图次，分别对应起点正确、保留差、纠错差、净命中差。
- recent_dev 表示前一期 V，new_dev 表示下一期 V。old_test 是到 t 为止的全部官方旧类，earlier_test 排除第 t 期，recent_test 只含第 t 期，new_test 是 t+1 期，seen 是 t+1 期所有已见类。所有正常预测都在全类别上竞争。旧组内部只在旧类候选内重排，分届统计仍使用相同旧类候选集合。
- ARMS.csv 列出所有实测端点的绝对比率。FF 为真实训练端点，FW 仅在任务末调整聚合，其他端点只改变相对于本期初始状态的净更新长度。Zero 仍有本期拟合的统计分类头。COUNTS.csv 对图次求和，对准确率和保持率按九点等权。不同起点可能重复出现相同图像，不应将总计数当作独立样本。
- CROSSINGS.csv 每行是描述性曲线与 FW 的新类 V 命中数相交的一处。right_weight 为右端权重，其余指标均用同一权重，差值为 FW 减两端期望。PAIRED.csv 中的 curve_ 字段分别按最近届或全部旧类最高对照保持率选择最保守的描述值。没有覆盖时保留空白。该计算不影响任何实测端点。
- SUMMARY.json 给出实测主判据、各种子均值和曲线覆盖。prior_gains 以 t 期 FW 比 FF 多答对的图为条件，记录它们在 t+1 期各候选上的命中。两期之间始终只传递 t 期 FF。没有将两条更新轨迹持续训练到底。

## 授权环境下的复现

沿用[第一阶段](../accumulation_20261229/README.md)的单卡、归档、确定性环境和独立运行目录约定。把第一阶段的 driver.py 作为 previous.py，保留 geometry.py 及其依赖，驱动程序改用本目录的 driver.py。设置 PREV_RUN 为完成第一阶段的只读运行目录，需要其中的 complete.json、九份 point 文件和 cache_{seed}_{t}.npz 私有聚合因子。若无因子须先从授权权重和数据按第一阶段协议恢复。新目录 clock.json 记录 started、deadline 和 cap，时间单位为 UNIX 秒，容量为字节。由受硬超时和存储监督的 `python -B batch.py` 运行，续跑必须共用首次时钟。

前期缓存恢复本次需要的编码器和递推统计，旧临时训练行不用来预测或优化下一期。所有选档只访问当期 Q，锁定后才读取新旧 V 和官方评估集。原图、特征、私有因子、路径与逐图预测不在公开包内。
