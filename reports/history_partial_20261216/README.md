# 在 RRS 子空间内做部分谱均衡

[探索协议](PROTOCOL_ZH.md) · [公式、推导与边界](METHOD_ZH.md) · [实测结果](RESULTS_ZH.md) · [判定](GATE.csv)

这次使用 seed 0 和 2 的原等谱轨迹各三个起点，分别从 T3、T6、T8 开始前的存档独立分叉。每个起点五个训练臂，每臂一轮，未改变原有学习率。旧缩步实验的[未判定记录](../matched_extension_20261216/GATE.csv)保留。此前两个种子在等新类率下的旧类优势是提出本问题的线索，不能作为本模块的验证成绩。

## 如何复算

在本目录对已发布 CSV 执行以下命令。统计只用 Python 3.10 以上标准库。图依赖 NumPy 与 Matplotlib。

~~~sh
python3 -B summarize.py
python3 -B changes.py
python3 -B transitions.py
python3 -B figure.py
~~~

首次从运行目录导入时对第一条命令设置 INPUT_DIR。日常复算请保持未设置。训练和复核需要保留上轮证据的同一代码树、具备合法使用权限的数据及本地原始模型存档。公开资料不包含图像、逐样本预测、模型权重、私有路径或凭据。

## 怎么读表

- [PER_STAGE.csv](PER_STAGE.csv) 为 30 个独立分支的起点编号、样本量、命中数和聚合变化。E 为原等谱，D 为固定原步长的 AdamW，H 为保留真实历史高响应方向的部分均衡，U 为按 H 的同提议转角做统一均衡，X 为等秩随机保护。U 读取由 H 确定的角度，控制方向选择而非信息量。X 仅匹配保护维数。aggregate_F、relative_change 和 aggregate_angle_deg 是聚合后在实际权重空间的范数、相对 E 的变化和角度。
- val 表示 S 训练后在当期训练内留出 V 上评估。V 只有新类，旧类来自固定的官方测试。old 和 new 以真实类别分组，模型在全已见类中预测。within 为组内重新预测的正确数。stolen 仅计组内正确而全候选错误，cross 包含所有跨组误判。won 和 lost 分别统计对 E 的配对得失，不能从两列推回两个非 E 臂之间逐样本的成对翻转。新旧两组的测试命中相加为全已见命中。
- [CLIENTS.csv](CLIENTS.csv) 为匿名客户端 V 计数和支持样本数，每个起点十个端。主结果按 V 样本合并，再对起点等权。[MEANS.csv](MEANS.csv) 是各臂百分数。[PAIRS.csv](PAIRS.csv) 和 [SUMMARY.csv](SUMMARY.csv) 是 H 减其他臂的百分点。两张表中带 net_ 的是命中数之差。[CHANGE_COUNTS.csv](CHANGE_COUNTS.csv) 与 [CHANGE_SUMS.csv](CHANGE_SUMS.csv) 分解组内命中和加入另一组后丢失的净变化，负的 stolen 为减少。客户端胜负以同端净命中数判断。各期和种子可反复评估同一图像。
- [TRANSITIONS.csv](TRANSITIONS.csv) 记录每个分支相对 E 从错变对、从对变错的图次，以及聚合后实际更新的变化。两项相加衡量正确性变化，无法识别从一种错误预测变到另一种错误预测。此项为事后诊断，不用于改变门槛。
- [SPACE.csv](SPACE.csv) 为 72 个起点与层组合的保护秩、历史迹、真实和随机投影覆盖率。[STEPS.csv](STEPS.csv) 依客户端、Q/V 和层汇总真实优化步，共 7,200 行。target 和 realized 为逐块范数之和，norm_error 为最大绝对写入误差，角度在块内求和。protected_change2、free_change2 使用本臂保护子空间，X 采用随机子空间。old_energy 和 old_energy_E 使用同一提议与历史，不代表分类遗忘。[NUMERICS.csv](NUMERICS.csv) 汇总数值校验和角度，保护与等角检查在 FP64 求解值上完成，实际写入步长用 FP32 记录。
- [GEOMETRY.csv](GEOMETRY.csv) 为聚合后事后几何分析。将各层 Q/V 权重更新拼接，按六个起点分别求 H、U、X 相对 E 的变化在 E 到 D 的直线上的投影。along_ED 是有符号投影系数，orthogonal_over_ED 与 remaining_to_D 分别为正交分量和距 D 的距离除以 E 到 D 的距离。该表与预定门槛分开。[geometry.py](geometry.py) 需要原始聚合因子与 PyTorch，可在具备只读模型存档的环境中以模型文件所在目录为工作目录运行。生成的 geometry.csv 在发布时命名为 GEOMETRY.csv。只复算准确率和判定时无需这些存档。
- [RESTORE.csv](RESTORE.csv) 记录基底和行空间复核，[CHECKS.csv](CHECKS.csv) 记录 T10 终态与原轨迹的差异。恢复重试时可跳过已落盘的完整分支或已打分的完整起点。此时单次进程实际读取的图像数可以小于不中断时的总量。关心完整性时应同时检查 30 个独立分支、6 组端点和 300 条客户端记录。

## 代码入口

[controlled.py](controlled.py) 实现投影求解、实际步长与对照。[validate.py](validate.py) 覆盖合成矩阵上的秩亏、零步、各向同性、非正交度量、坐标变换以及独立 SVD 表达。[run.py](run.py) 复用[原分支训练器](../input_equal_20261216/engine.py)，将独立起点与实际写入规则设为本协议规定的值。[evaluate.py](evaluate.py) 沿用[原评测](../input_equal_20261216/assess.py)的统一读出，要求五臂锁定才计算成绩。PRIOR 取[同步历史审计](../sync_compatibility_20261215)的只读运行环境，FORK_ENV 为[原训练器](../input_equal_20261216)的目录，END_BY 是外部绝对截止秒。脚本复用固定数据、历史、初始化和模型，启动前核查时间、空间和设备许可。训练只向全新的独立运行目录写入。
