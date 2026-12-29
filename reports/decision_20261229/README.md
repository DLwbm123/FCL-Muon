# 末轮三项配对诊断

[冻结方案](PROTOCOL_ZH.md)固定了三个问题、九个起点、足够显存的单卡串行运行和停止规则。使用原始等谱分支。所有分叉都在当前期初始化之前产生，W 和置换对照不进入连续训练。此实验不读测试图。

## 从统计量复核

将每个起点的 point_{seed}_{stage}.json、三个 end_{seed}.json 和 complete.json 放在 records 目录。在此目录执行 `python3 -B summarize.py`。只需要标准库。汇总器会校验十端计数、分叉划分、三态转移、求解约束、归档回放和测试读取数。STAGES.csv 列出每个起点的三项判据，FLOWS.csv 包含全部 108 行端点汇总，SUMMARY.json 为九起点等权结果。

每条两字母记录的第一位代表 F 状态，第二位代表相应候选的状态。H 为全类正确，J 为新类内正确但全类错误，I 为新类内错误。各端 V 的 JH 与 HJ 之差加总后除以本期 V 总数再乘以 100，得到直接竞争净增的百分点数。总命中变化还计入 IH 和 HI。四个 X 共用模型起点和样本，不能当作额外独立重复。Q 的 U 为 JH，yes 与 maybe 之和给出带安全余量的逐图乐观上界，shared_fixed_cap 为同一个可行函数在相同集合的实际修正数。不能把这些训练域数值当成测试准确率或历史图误伤率。

## 重新运行

依赖与 [原输入加权研究](../input_equal_20261216/README.md) 相同的授权数据、权重、环境、各自的三份 T1、历史等谱因子和末期状态。工作树基于 a87d5bc。运行目录需独立于原始存档，将以下文件复制至该目录。

- 此目录的 driver.py、batch.py、limits.py、region.py、gate.py、worker.py 和协议。
- [input_equal_20261216](../input_equal_20261216) 的 engine.py、steps.py。仅复用压缩观测、加载与恢复函数，训练使用原始等谱客户端。
- [rounds_20261214](../rounds_20261214) 的 matrix.py 和 [aggregation_20261213](../aggregation_20261213) 的 compare.py、aggregate.py。

在授权的同版本环境中将 PYTHONPATH 首项设为运行目录并加入原始研究代码、依赖目录和归档路径，保留 BASE0–BASE2 和 PATH2–PATH4 的映射，分别指向三份 T1 根和三份后续轨迹目录。设置 ARM 为 rrs_shared，COHORT_ROOT 为运行目录，CUDA_VISIBLE_DEVICES 为一张显存充足的卡所对应的 UUID。保留确定性配置 CUBLAS_WORKSPACE_CONFIG=:4096:8、MKL_NUM_THREADS=4、OMP_NUM_THREADS=4、OPENBLAS_NUM_THREADS=1。将临时目录与各类缓存重定向到专用运行目录，禁用在线下载。首次运行前在运行目录创建 clock.json，填入 started、deadline 两个 UNIX 秒数及 cap 字节数。复现须使用已授权预算，任何续跑共用初始时钟。

从专用运行目录执行 `python -B batch.py`。该入口持有互斥锁，启动带硬超时的单个训练进程并独立核查时限与新增空间。未通过回放校验或缺少 complete.json 时，不应视为三项实验完成。私有存储映射、逐图记录、模型和图片不包含在交付物中。
