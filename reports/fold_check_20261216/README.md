# 两折训练统计能否帮助选择中间层判别方向

[运行前协议](PROTOCOL_ZH.md) · [结果与结论](RESULTS_ZH.md) · [分阶段摘要](STAGES.csv) · [逐组计数](PER_STAGE.csv) · [判定表](GATE.csv)

## 复算

在本目录用 Python 3.10 或更新版本执行以下命令，仅需要标准库和已公开的五份聚合表。

~~~sh
python3 -B summarize.py
~~~

- [CHECKS.csv](CHECKS.csv) 记录每期训练图数、审计留出数、持有方整块划分与类内回退、两折总和、直接矩校验误差。首期核对存档类中心和按端矩阵求和。probe 仅用当前拟合图。
- [DIRECTIONS.csv](DIRECTIONS.csv) 记录 G 与 F1–3 的秩、旧类及新类平均平方降损、秩一可行性、对偶上界、投影误差和分解。alpha 为求解时混合旧、新验证降损的系数，与数据划分的 Dirichlet α 无关。乘以正交对比矩阵后，类别平均方向已消去。
- [SETTINGS.csv](SETTINGS.csv) 记录每期的扩展秩或插值系数。A 是基础岭回归，B 是使用完整拼接特征的岭回归，L 是冻结 dense LDA。C 与 G 实际秩相同，C32 用固定上限。D 是最优统一插值，Dmatch 匹配验证输出改变量。E 只看平均降损，F1–3 在同类同数量下打乱分折，G 是候选方法，H 去除残差交互项并匹配 G 的秩。
- [PER_STAGE.csv](PER_STAGE.csv) 为 9 期 × 13 条轨迹。old_hits、new_hits 均在全已见类竞争中计算。old_in、new_in 表示把候选限制在对应类别组内的命中数。old_to_new、new_to_old 表示把图像预测成另一组中任何类别的图次。loss 是按样本平均的对比空间平方损失，LDA 分值不可直接比较，故该项留空。T2 没有独立旧类审计图，旧类率留空。
- [SWAPS.csv](SWAPS.csv) 比较每个阶段两组预测的逐图得失。lost 表示参照组正确、后者错误，gained 反之。either_pp 为逐图取两组任一正确相对参照的准确率增量。重复出现的审计图次不可当作独立样本。
- 复算输出 [SUMMARY.csv](SUMMARY.csv)、[STAGES.csv](STAGES.csv) 和 [GATE.csv](GATE.csv)。AIA 使用 T2–T10 各期审计命中率等权平均，旧类、新类、内部与互判率在 T3–T10 上等权。单位为 %，差值用 pp。GATE 的 main 标记性能筛查，其余只供机制归因。C32、H、F 不参与选择最佳整轨迹参照。

可选运行 python3 -B figure.py 绘图，另需 NumPy 和 Matplotlib。

## 模型与计算

令 $X$ 为末层单位 CLS 与两个固定中层单位注意力输出的拼接，两个中层各缩放 $1/\sqrt{2}$。令 $H$ 为已见类别的正交 Helmert 对比基，$Y$ 为原始 one-hot 标签。每折按任务累加

$$
G=X^\top X,\qquad B=X^\top Y,\qquad n=Y^\top\mathbf 1.
$$

扩类时给旧 $B,n$ 补零。训练折分别计算末层岭回归 $\Theta_0$（多余行置零）和拼接岭回归 $\Theta_1$，每个样本的平方损失平均值加 $\|\Theta\|_F^2/2304$。在另一折的历史样本或当前样本上，从统计量计算

$$
R(\Theta)=H^\top\mathrm{diag}(n)H-H^\top B^\top\Theta-\Theta^\top BH+\Theta^\top G\Theta.
$$

对两侧互换的结果求和除以该组样本数，得到 $M_g=\operatorname{avg}(R(\Theta_0)-R(\Theta_1))$。对正交投影 $P$，带约束的解为 $\Theta_0+(\Theta_1-\Theta_0)P$，其相对基础通路的折外降损恰为 $\operatorname{tr}(PM_g)$。G 最大化两个组降损的较小者。固定整数秩时对混合矩阵前若干特征值之和做一维最小化，若截断位置有重根则在重根空间内连续旋转平衡两个组。允许秩零。最终在全部拟合图上重新求解，仅用选定的投影组合两个模型。

每组误差分解采用两折系数均值和半差 $\bar\Theta,\delta$。记 $G_g$ 为该组 Gram 之和除以该组总数，$G_-,B_-$ 为两侧原始统计之差除以该组总数，$B_-$ 已乘以 $H$。定义 $\mathcal S(A)=A+A^\top$。交叉验证误差由三项组成

$$
R_g^{cv}=R_g(\bar\Theta)+\delta^\top G_g\delta+
\mathcal S\left[\delta^\top(B_--G_-\bar\Theta)\right].
$$

表中的 average、disagreement、cross 为基础模型各项减去扩展模型各项，再与所选投影取内积。因此负值表示该部分降低了预测收益。H 重求去掉第三项后的同秩投影。这里的分歧来自两折拟合，含回退类，不代表纯客户端效应。

## 从原始环境运行

原始运行沿用本仓库 [同步诊断](../sync_compatibility_20261215/worker.py) 的环境、权重恢复、分类协议和存储守卫。需具备独立授权的 ImageNet-R 训练集、T1 检查点、原分区清单、已有 Python 环境、源码依赖和指向这些输入的私有 env.sh。将本目录程序放入新的专用输出目录，设置 PRIOR 指向上述同步诊断运行目录，确认 GPU7、挂载和剩余空间满足条件后运行 bash start.sh。启动器不下载任何权重。engine.py 可以单独在 NumPy 下运行，检查合成矩阵的公式与优化器。stage.py 另需 SciPy。

[run.py](run.py) 仅用固定主干前向，以原分区模拟按端可加的统计量。为了避免反复加载主干，在内存中排队每期两折统计，求解器严格按时间顺序更新。审计特征仅在独立的评分路径使用，九期参数全部确定后才评分。没有分布式传输、通信压缩或隐私保护实测。所有图像、标识、逐样本特征、分折统计和权重均不公开。