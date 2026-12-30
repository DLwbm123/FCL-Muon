# 复算说明

[运行前协议](PROTOCOL_ZH.md) · [实验报告](RESULTS_ZH.md) · [计数复算](summarize.py)

- 用 Python 3.10 或更高版本在本目录运行 `python3 -B summarize.py`。只用标准库，从 records 重建 STAGES、SUMMARY、DRIFT、AGE、TRAIN 表和 SUMMARY.json。试验为单一开发路径，不能从这些计数推断跨顺序显著性。
- driver.py 维护真实训练、独立参考回放、冻结控制和只用于评估的分支。objective.py 定义归一化特征距离。运行环境中 sequence.py 对应 [原十期程序](../sequence_20261230/driver.py)，contrast.py 对应[原排序实现](../sequence_20261230/contrast.py)。其余受版本控制的依赖与原运行一致。训练还需原数据、预训练权重、划分文件及原参考因子。每次运行必须单独分配空目录，原参考目录只读，检查程序与数据协议后才可运行。没有在此分发训练图、历史权重、逐图特征、服务器路径或访问凭证。
- 指标均为百分比，差值为百分点。各期目标是全部已见开发图。old_inside/new_inside 仅在正确组内候选时的判别能力，old_to_new/new_to_old 是全部旧图和新图分别被分到另一组的比例。old_nongroup/new_nongroup 是组内本来答对而因组间竞争丢失的比例。shared_keep 与 shared_rank_loss、shared_group_loss 使用上期 FF 答对集合，self_keep 使用自身集合。BWT 和最终遗忘按类别批次等权。
- DRIFT 的 train_feature、old_feature 是新训练图与旧开发图的平均单位特征平方位移。old_full_residual 用当前训练拟合的 Full 映射预测同一旧图，old_center、old_step、old_static、old_carry 均先对每一类别均值求平方距离，再对类等权。AGE 进一步分出每期各历史批次，last 用上一期均值不动，step 用一步预测，static 用引入时均值，carry 用从引入时开始累积的预测。这里的真实中心均来自同一个开发子集上的配对观测，与历史训练图重算统计的诊断不同。TRAIN 分轮记录交叉熵和归一化特征平方距离，按训练图像访问量加权。
