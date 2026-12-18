# ImageNet-R T2 分开交换 Q、V 的谱形

[事先协议](PROTOCOL_ZH.md) · [实验报告](RESULTS_ZH.md) · [24 个端点](PER_ENDPOINT.csv) · [分工判据](GATE.csv)

## 数据结构

每个种子有两个接收方向。接收方决定原始左右奇异向量、逐块范数和输入因子。A 表示 AdamW，E 表示逐步等谱。两位谱源编码的先后顺序始终是 Q、V。按谱源读列，不把交换方向当成支持和反对两组独立证据。

| 接收方 arm | AA | EA | AE | EE |
|---|---|---|---|---|
| adamw | native | q_only | v_only | shape |
| equal | shape | v_only | q_only | native |

同一列的接收方仍可能有不同的输出。AA 和 EE 是按两种接收方向平均后的谱形条件，不能把二者的均值差读作两个原生优化器之差。上轮另有一个名为 both 的操作会改变范数，这次不使用。

- [PER_ENDPOINT.csv](PER_ENDPOINT.csv) 每行一个端点，source=new 为本次新增，archive 为已核验复用。保留实际头的原始计数、四种头的准确率和核心误差。无前缀的准确率为实际读出，单位为百分数。old/new 按真实类别拆分，预测候选为全部 40 类。within 只在相应的 20 类内判断。lost 仅统计组内正确又输给另一组的比例。old_to_new、new_to_old 是全部跨组误判率，可能包含组内已错的图。
- [READOUTS.csv](READOUTS.csv) 每个端点四行。actual 采用 OAT64 中心与 Full rank64 散布。one_step 用重算的上期统计做同一步迁移。joint 在当前编码器上重新估计全部已见类统计。full 的中心和散布均用原 Full 迁移。gain/loss 是同端点相对 actual 的读出变化，不能跨端点直接当作翻转数。
- [GEOMETRY.csv](GEOMETRY.csv) 记录 U、I、I_over_U、full_I、当前训练特征位移 current_mse、散布单步平方误差 scatter_innovation 及[原递推分解](../history_propagation_20261217/PROTOCOL_ZH.md)。旧中心 U、I 均除以旧类数，散布误差未除维度。上期误差为零时 amplification 无定义，保留空白。
- [CHECKS.csv](CHECKS.csv) 每个新端点一行，step 为相应投影 12 块原范数的平方和开方，change 是换谱前后物理矩阵差的同口径范数，relative_change 为两者之比。train_loaded、test_loaded、peak_allocated_mib 是该接收方两端点共享的合计或峰值，不可再按行相加。
- [EFFECTS.csv](EFFECTS.csv) 包含逐种子逐接收方、种子内均值、接收方向均值和总体均值。q_at_A 是 V 固定为 A 谱时 Q 从 A 到 E 的效果，v_at_E 是 Q 固定为 E 谱时 V 从 A 到 E 的效果。phi_Q、phi_V 是两个条件效应的平均，joint 表示 EE 减 AA。J 是有符号交互，abs_J 先逐对取绝对值再平均，不能由平均 J 取绝对值替代。这里的 joint 列与重算头的 joint_ 指标前缀含义不同。
- [SUMMARY.csv](SUMMARY.csv) 只保留总体均值。[MIXED.csv](MIXED.csv) 对每个混合格同时列出相对 AA、EE 的差值。[GATE.csv](GATE.csv) 按协议分别核对两个主指标和联合分离条件。准确率差以百分点为单位，几何项按自身量纲给出。数字保留计算精度，报告四舍五入。

## 复算和运行

公开 CSV 足以独立复算归因和判据。在本目录使用 Python 3.10 或以上执行以下命令，无需模型、图像或第三方库。

```sh
python3 -B analyze.py
python3 -B figure.py
```

若有原始分片目录，可先运行 `python3 -B analyze.py INPUT`。输入为 prior_points、prior_diag 和六组 points、diag、verified CSV。前两张表仅含通过收据核对的 T2 native 与 shape。

重新前向需要获授权的训练数据、T1 及 T2 因子和原数值环境。依赖固定版本 [d7690ff](https://github.com/DLwbm123/FCL-Muon/tree/d7690ff22163bd4f4fe12cda659fb424316faf75/reports/spectrum_swap_20261218) 的 entry.py、blocks.py 和完成的 T2 分片 0–5。变量 PARENT 指向上述运行目录，PRIOR 和 READOUT 分别指向同步配对与历史递推运行目录，END_BY 为包含重试的统一 Unix 截止时间。独立工作目录只需本次 probe.py、start.sh、PROTOCOL_ZH.md。由执行方按资源约定使用 `bash start.sh`。计算固定在物理 GPU7，不会启动优化器。运行日志、环境路径、图像、模型和逐样本特征不在发布范围。
