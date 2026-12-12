# 如何核对后期配对

本目录中的配对是同一历史轨迹的后半段。起点、采样和判定详见[运行前协议](PROTOCOL.md)。原轨迹及归档均只读。用户随后取消了每 30 分钟自动监测，本轮在当前会话中跟进，未重置任何实验时钟。

- 原程序来自 [dcb1ae3 的十二小时实验](https://github.com/DLwbm123/FCL-Muon/tree/dcb1ae3/reports/performance_12h_20261210)。使用原 Python 环境、原清单、同一骨干、此前运行根与其最新可恢复状态。按入口约定提供 SOURCE_ARCHIVE、REF1、REF2、ARCHIVED_PYTHONPATH、PYTHON_BIN。SOURCE_ARCHIVE 同时含原九组的阶段回执、恢复点和运行栈。REF1 和 REF2 分别是对应数据集和种子的冻结数据与 T1 归档根。私有数据路径、训练图片、特征及检查点不随报告公开。
- 在单独目录放入本目录的 start.sh、dispatch.py 和上轮入口 entry.py、reference.py、design.py。首次启动用 bash start.sh。恢复只使用原 clock.json 和相同的输出目录。按任务序号先检查已完成回执，再从原始队列中取首个缺失任务。不要让两个队列同时写入同一目录。
- 用 python3 assemble.py 加回执根目录路径重建表格。只需要 queue.log 和数字目录内的 stageNN.json。尚未导入的前缀可置于 history 下的相应数字目录。程序复核上轮计数、历史通信、同阶段样本分母、共同起点、客户端集合和两种更新方式的访问量与步数。用 python3 figure.py 从成对阶段数据重建图。上轮报告目录及历史对照表随仓库提供。
- PER_STAGE 给出每阶段原始计数和百分数。PAIRED 保留等谱减 AdamW 的配对差。WINDOWS 先按各期各自样本分母归一，再对指定首末阶段等权。T1 没有旧类，T1 起窗口不汇总旧类率。会影响总体的旧、新类贡献都用各阶段全部测试样本作分母，逐阶段相加等于总体差。
- COST_BY_STAGE 的训练访问与优化步表示一条完成轨迹的逻辑开销。阶段时间按历史、本轮分列，以秒为单位。历史 T1 来自共享归档，没有起始计时。remaining_process 只计本轮续跑部分，whole_process 包括重载，trainer_stage 由外部方法自身计时。协议字节从累计计数相减得到，PILoRA 本身按阶段记账。rrs_bytes 是已包含在小计中的实际压缩上传字段。时间、逻辑字节和落盘占用含义不同。
