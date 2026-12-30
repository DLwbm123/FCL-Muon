# 复算和实现说明

[冻结方案](PROTOCOL_ZH.md) · [结果](RESULTS_ZH.md)

1. 在本目录用 Python 3.10 或更新版本运行 `python3 -B summarize.py`。只用标准库从 records 的十期计数和审计量生成 SUMMARY.json、SUMMARY.csv、STAGES.csv、FIT.csv 和 AGE.csv。另可用 NumPy 执行 `python3 -B check.py`，检查合成映射、联邦汇总与截距岭解、残差计算和迹约束。检查不读取图像。
2. driver.py 依赖[原十期载体](../sequence_20261230/driver.py)，运行时命名为 sequence.py，同目录的 contrast.py 沿用原实现。复现完整推理另需各期 FF 和 KD 因子、预训练权重、相同划分及原数据。SEQUENCE_ROOT 指向[原始 FF](../sequence_20261230/RESULTS_ZH.md)的只读目录，PAIRED_ROOT 指向[教师配对训练](../stability_20261230/RESULTS_ZH.md)的只读目录。COHORT_ROOT 是独立、受超时和空间守卫保护的运行目录。未发布数据、权重、服务器入口及样本特征。
3. 各指标为百分比。准确率和命中字段沿用配对训练。FIT 中 ignored_cross 是训练图类内预测值与残差交叉项之和的 Frobenius 范数相对于真实后测协方差的比值，unchecked_error 为直接忽略交叉项的相对误差。trace_gaps 为实施当期投影前，候选历史散布相对目标迹的超出比例。scales 为真正使用的缩放系数。AGE 中 paired 从开发图在引入期的均值开始预测，training 从训练图的均值开始预测。两项均与同一批开发图当前实际均值比。只用于评估。
4. Base 名称省略后缀。Cross、Direct 和 Offset 仅改中心，Within、Residual、BaseTrace、WithinTrace、Budget 仅改散布。CrossResidual 和 CrossBudget 同时改变两项。所有方法共用当前新类统计，均未改写真实训练载体。各分支重算均值和分类头，归一化约束只作用于旧类部分。
