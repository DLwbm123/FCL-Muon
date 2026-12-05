# ImageNet-R 无标签同求解器对照

复用[上一轮冻结协议](../class_contrast_probe_20261205/PROTOCOL.md)的检查点、seed 0/1、T2–T5、第 2/6/11 层、原 RRS support 与官方新类测试图像、预处理、Gram 编码、64 维候选空间、rank32 和闭式最近类均值读出。旧报告中原 RRS、全局类均值加权和客户端校正的逐单元输出在同轮重算并与存档比较。

唯一新增的选基条件为 `solver_only`。它求解 `match_exposure`，效用只含按 trace 归一的当前 Gram，类散布权重固定为 0。与全局类均值加权共用历史 trace 匹配目标、求解器和 99% 当前 Gram 覆盖下限。三个归因项为 `全局加权 − 原 RRS`、`无标签求解 − 原 RRS` 和 `全局加权 − 无标签求解`，24 单元等权报告宏平均准确率及余弦 margin。无标签只作用于选基，评估读出的类原型仍按共同规则使用 support 标签。

运行脚本 `class_contrast_probe_20261205/probe.py` 并设置 `ADD_SOLVER_CONTROL=1`。只做冻结前向、统计和谱求解。24 个配对单元全部完成即停止，硬上限 23 分钟，预计写入低于 10 MB。
