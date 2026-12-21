# ImageNet-R 双预算谱聚合的两种客户端目标

[训练前冻结的协议](PROTOCOL_ZH.md)规定了 D、M 两条连续轨迹以及原始等谱 F 存档的角色。只恢复一次相同的 T1 起点到各自独立的目录。每轮计算三个候选，只有本轨迹的预定目标传到下一轮。此处的 M 是在与 D 相同的两个约束下对归一化间隔收益做样本加权。它与此前直接回归本地权重的 W 是两种不同的算法。

## 复核结果

公开计数表随实验结束发布。保留仓库现有相对目录。在本目录用 Python 3.10 或更新版本执行 `python -B summarize.py check`，只用标准库。程序读取以下六份数字表，以及同仓库的 [原等谱存档](../rrs_spectrum_replication_20261207/PER_STAGE.csv) 和 [F 逐图审计的汇总](../rounds_20261214/PER_STAGE.csv)。生成汇总、阶段、逐轮和保留数表，以及中文报告。

- TRAINING 记录两条轨迹完整训练后的正式读出。每期训练步数核对原轨迹，checks=1 表示阶段重载、历史提交、客户端访问量及步数通过检查。T1 和 F 由归档计数补入 PER_STAGE。原始准确率按命中数除以各自分母。SUMMARY 的 old、new、old_within、new_within、centered 列均为 T2–T10 等权均值。
- CHECKS 是从 T1 重放所有轮因子后与最终模型的 QKV 逐张量比较。COUNTERS 为历史训练代码累计的协议计数，包含 T1。formal_cumulative 仅为原训练代码所记字段的小计，不含双预算专用传输。wire_cumulative 是累计 RRS 编码包字节。peak_bytes 是训练进程至此的峰值已分配显存。
- PROBES 给出每个当期端的训练量、间隔探针数、单端理论尺度、三个候选的一阶收益和预先选定的跟踪端。SOLVES 记录两个候选的实际步长比、最大历史响应比、相对历史响应 Frobenius 范数和数值上界。utility、upper、gap 是以各自同轮平均更新为零点的归一化效用、上界和差距。两个目标值的定义不同，不直接相减。
- CLIENTS 是只读重放所得的端级计数。slot 是该期划分中的端号，非真实用户标识。track 表示用于产生轮起点与本地端点的训练轨迹。candidate 表示临时部署哪个聚合结果，其中 F 是同轮的样本加权平均。只有 candidate 等于 track 时才是实际采取的动作。相同 track、stage、round、slot 的三行共享起点和本地判定，请勿相加计作三批数据。
- ROUNDS 和 STAGE_RETENTION 逐级累加图次。后者 stage=0 是九期汇总。gain 统计起点错而本地对的图次，kept 表示集合中聚合后仍正确的数目，lost_old 统计丢失且被判到旧类的数目。rescued、extra_lost 仅在 gain 集合内与同轮 F 配对。stage_kept 是 gain 集合在真实阶段末仍正确的数目，kept_to_end 还要求本轮该候选保住。margin_gain 是本端临时头正确新类相对最强旧类的平均间隔相对轮起点的变化。min_margin 先按端取最小再按轮等权，weak_margin 在训练探针预选的端上计算。命中率不同于间隔，零分母不填零。

## 复现训练

沿用[原连续训练环境](../rounds_20261214/README.md)、[只读端点环境](../shared_update_20261215/README.md)和[双预算求解器](../bounded_update_20261215/README.md)。需有原数据许可、原预训练权重、原冻结运行和相同的 CUDA 环境。无需上传这些文件即可复算上面的汇总。运行目录放本目录的五个执行脚本 start.sh、driver.py、study.py、step.py、post.py，以及上述原始两张表，依次命名为 control.csv、prior.csv。

启动时传入 BASE0、PATH2、PYTHON_BIN、ARCHIVED_PYTHONPATH、SOURCE_ARCHIVE、MIRROR、ENDPOINTS、ROUND_ARCHIVE、PRIOR、LAST、REF_ROOT 等与双预算实验相同的环境配置，FIRST 指向原共享更新程序，BOUND 指向原双预算求解器。不要放入重复命名的 worker.py 或 run.py。确认设备与数据权限、存储和冻结协议后在独立目录执行 `bash start.sh`。driver 按 D 训练、M 训练、D 重放、M 重放顺序执行，保留原始时钟。step.py 先记录完整任务起点统计，再按轮保存客户端因子和低秩更新，前四轮原地合并并重置本地基。原 factors 文件只含第五轮，重建必须依次使用每轮 point 文件。post.py 从只读 T1 恢复，只评估当期新类的客户端划分。阶段末的实际判定来自训练时正式读出。gather.py 在四个进程均完成后只收集预设的计数、数值诊断及检查表。不发布任何图像、样本索引、掩码、训练权重、逐样本梯度和机器环境。
