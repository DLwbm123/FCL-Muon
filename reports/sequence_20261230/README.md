# 训练集内部的完整联邦类增量验证

[预设方案](PROTOCOL_ZH.md) · [主要结论](RESULTS_ZH.md) · [逐期命中](STAGES.csv) · [各种子](SEEDS.csv) · [逐候选](SUMMARY.csv) · [判据](SUMMARY.json) · [求解开销](FIT.csv)

## 用公开计数复算

在本目录执行 `python3 -B summarize.py`。使用 Python 3.10 以上标准库和 records 中的聚合计数。程序检验每期训练访问数、全类别与各届加总、顺序、配对得失、归入新旧组的恒等式、旧图纠错和完整提交次数。聚合文件本身不能复核逐图身份。运行驱动在统计之前逐图断言分组相同、选中新类时具体类别相同。

主指标 acc 是全已见类别共同竞争下的正确率，T2–T10 平均作为干预期 AIA，aia10 含共同 T1。centered_acc 按引入期每 20 类分别减均值，只作辅助。old_acc 与 new_acc 都按所有类别共同预测，old_inside 只从旧类中选。late 是 T8–T10，final 是 T10。

| 指标 | 起点和分母 |
|---|---|
| self_keep | 该方法自己上期答对的旧图 |
| shared_keep | 上期 FF 答对的旧图，对每个候选都用同一批 |
| shared_rank_loss、shared_group_loss | 上期 FF 答对、本期错到另一个旧类或任一新类，分母与 shared_keep 一致 |
| common_keep_diff | 该候选与 FF 上期共同答对图中的保持率差，候选减 FF |
| common_w_diff | 同样定义，参照换成 FW |
| forgot、bwt | 先对每届计算历史最高减当前、当前减首次准确率，再对旧届等权。均值文件也列出末期值 |

## 模型与方法

FF 是真实且唯一持续写入历史的 FedAvg 轨迹。FW、G150、G200、X1 仅改变任务末的部署候选，依次为五轮输入回归累计修正、放大 1.5 倍、放大 2 倍和保持沿 FF 投影与垂直长度的错配。所有候选单独重建自己的 OAT64 中心、Full 散布和 LDA。每到新任务由相同的 FF 状态开始训练。历史样本只在隔离的评估代码中出现。

各端点的 cell 后缀表示对该端点再做[端内同类配对的排序传递](../contrast_20261230/PROTOCOL_ZH.md)。identity 直接将上期头用于当前特征，shift 只改均值，raw 是全局普通回归，client 只按端去均值，shuffled 在同一端同一类打乱位移，newmean 用当期图的均值替代历史中心，parallel 用第二次 FF 前向。不同层次的错配不可混为一谈。

## 在授权环境运行

使用[早期实验环境](../decision_20261229/README.md)的依赖、数据目录、预训练骨干与三套原始 manifest。把[第一阶段](../accumulation_20261229/driver.py)另存为 previous.py，把[留出延伸](../retention_20261229/driver.py)另存为 previous_step.py，保留其依赖。加入本目录 driver.py 和 contrast.py。因复用函数的模块初始化需要，PREV_RUN 可指向空的独立工作目录。本轮不读过去的训练因子。只用三套 BASE 映射指定的预训练权重、原始配置与数据，诊断集设为空，不加载历史 T1。建立独立 clock.json，配置单卡可见性、确定性环境、独立缓存与输出目录。在监督和超时保护下执行 `python -B batch.py`。技术重试须保留初始时钟，不得覆盖独立实验。

RRS 用项目实际编码包长度计费。FIT 的 formal_bytes 是 cell 估计的上三角矩与完整交叉矩按 FP32 计算的理论字节小计，不包含其它配置、基础模型广播、诊断分支、选基与网络开销。多候选复用本地代码模拟不同客户端，不声称已部署跨机通信、安全聚合或隐私防护。原图、私有权重、逐图预测及计算环境不公开。
