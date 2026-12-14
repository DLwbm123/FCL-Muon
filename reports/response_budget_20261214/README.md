# 同一历史响应预算下，按谱分配能否比统一缩步多保住旧类？

[结果和图表](RESULTS_ZH.md) · [预先冻结的协议](PROTOCOL_ZH.md) · [主判定](GATE.csv) · [逐端点](BY_POINT.csv) · [逐客户](CLIENTS.csv)

对 ImageNet-R 的两个等谱种子，各复原 T2、T5、T10 的首轮。每处的 10 个本地更新固定，只改变服务器如何合并它们。评估后回到原存档。这里的观测单位是六个配对起点，跨种子、跨阶段会重复使用图像。首轮准确率不能当成十阶段 AIA。

## 读表

[协议](PROTOCOL_ZH.md)给出公式、数据划分和判据。`start` 为零增量，F 为 FedAvg，W 为普通加权回归。M、C、H 分别全局缩放 W，匹配 F 的实际权重范数、当前响应平方、历史响应平方。D 用一个共享乘子在 F 的历史预算内最小化客户响应拟合误差。**主比较为重建头 D 减 H。** Y 统一缩放 W 使当前响应平方等于 D。L 取前 11 层 W 与末层 F，T 取前 11 层 F 与末层 W。

`head=rebuilt` 将支持集 S 上的 OAT64 旧中心迁移与 Full 的 rank64 散布合并，加入当前类统计后重建 LDA。`frozen` 使用同一起点 P 上的固定头。P、Q 是当轮支持集的两部分，均参加过本地更新。重建头在 Q 上做校准比较时仅用 P 建头，正式评估时使用整个 S。两种读出各自从 M、C、H、Y、W 选出 Q 命中最接近 D 的 `selected`，在派生表里记作 `Qmatch`。它复用已有前向。V 从当前阶段留出，不参与该轮更新、读出拟合与匹配。不同的读出可能选中不同分支。

四个前缀 `q_`、`v_`、`old_`、`new_` 对应校准新类、留出新类、测试旧类、测试新类。`n` 为图像数，`hits` 为全已见竞争下的命中数，`within` 为仅在所属组内分类的命中数。`cross` 为预测落入另一组的图像数，`stolen` 为组内正确却被另一组抢走的图像数，等于 `within − hits`。`loss` 为对另一组的平均竞争损失，逐图取 $\log(1+\sum_{j\in\mathrm{other}}\exp(\ell_j-\ell_y))$。`R` 为同头起点损失减当前损失。`start_lost`、`start_gained` 和 `kept` 对应相对零增量丢失、新增及保留的正确图数，`fed_lost` 和 `fed_gained` 的参照是 F。

`old_retention` 以同头零增量判对的旧图数为分母，`old_acc` 以全部旧图数为分母。`all_seen` 在各端点按新旧测试计数合并计算。每个端点内先合并十个槽位的图像，再对指定端点的百分数取算术平均。`v_lowest` 和 `v_lowest_gain` 分别是每处最低的客户 V 准确率和最小的客户 V 降损，客户可以不同。各差值表中准确率差用百分点，损失差保留原单位，计数按组求和。跨起点加总只表示图次。

## 复算

在本目录运行，使用 Python 3.10+、NumPy 和 Matplotlib，保持断言开启。复算无需 GPU、图像或模型。下列命令将派生表和图写入独立目录。最后一段核对公开的旧实验参照。

```bash
out=$(mktemp -d)
python3 report.py "$out"
python3 plot.py "$out" "$out"
python3 - <<'PY'
from pathlib import Path
from collect import controls
from report import read
controls({k: read(Path(k.upper() + ".csv")) for k in ("clients", "check")}, Path(".."))
PY
```

- [solve.py](solve.py) 定义主比较、对照、匹配和谱求解器。`selfcheck()` 在非对易矩阵、松弛与紧约束以及历史矩正比于当前矩的特例上检查求解。
- [worker.py](worker.py) 复用[既有只读前向](../gain_match_20261213/README.md)。六处分别在读取该处 V 和测试输入前写入校准记录。原始保存端点、图像、模型、预训练权重、数据划分及其运行环境需要另行提供。公开输入表允许从计数复算统计结论。
- 在授权环境复原前向时，将 [start.sh](start.sh)、worker.py、solve.py 放在空的独立运行目录中。沿用[历史复原](../one_round_20261213/README.md)的 `MIRROR`、`SOURCE_ARCHIVE`、`ARCHIVED_PYTHONPATH`、`PYTHON_BIN`、`BASE0`、`BASE1`、`PATH2`、`PATH3` 和 `PREVIOUS`。`ROUND_ARCHIVE` 指向首轮复原代码，`ENDPOINTS` 指向保存十客户分片的[原聚合运行](../aggregation_20261213/README.md)，`PRIOR` 指向[范数对照运行](../norm_match_20261213/README.md)，`LAST` 指向[新类匹配运行](../gain_match_20261213/README.md)。保留原代码和逐端点 CSV。按冻结资源约束执行 `bash start.sh`，载入失败即停。恢复旧状态时只重放既有输入与参数。
- [collect.py](collect.py) 仅在有六处七类分片和两条结束记录时使用。`python3 collect.py RAW OUTPUT` 从原始汇总目录导入已有输出目录，交叉核验前两轮逐客户参照和[同源几何量](../mgsa_20261213/CHECK.csv)。[report.py](report.py) 从下列八张输入表复算，验证锁定选择、分母、分块与谱能量、同图流向和判定。[plot.py](plot.py) 从派生表重画两张图。

## 公开输入表

| 文件 | 记录范围 |
|---|---|
| [CLIENTS.csv](CLIENTS.csv) | 每个起点、读出、实测候选和客户槽位一行。`slot` 只在同起点内配对，`weight` 是客户在 S 的样本占比 |
| [LOCK.csv](LOCK.csv) | 两种读出的 Q 命中、选档、缩放系数或乘子以及该分支锁定时的测试读取数 |
| [CHECK.csv](CHECK.csv) | 基底误差、历史与当期 token 数、拟合值、实际 BA 范数、当前及历史响应平方、约束和正规方程误差、旧档损失误差。求解误差按起点重复记录 |
| [BLOCKS.csv](BLOCKS.csv) | 每层 Q/V 两块部署后的能量、步长平方、拟合误差与 B 最大奇异值。`layer` 从 1 开始 |
| [MODES.csv](MODES.csv) | 每块 32 个广义特征值 `h`、未约束解的当前能量和部署前缩放 `factor`。不含基向量 |
| [FLOWS.csv](FLOWS.csv) | 从 `reference` 到 `arm` 的同图三态转移。H 为全类命中，J 为组内正确但被抢，I 为组内错误。三列相对 F/W 的共同统计随参照重复，只取一份 |
| [COHORTS.csv](COHORTS.csv) | 旧图按首次出现的阶段 `source` 分组的计数 |
| [END.csv](END.csv) | 每种子的 T10 复原误差、读取数与训练步数。`train_loaded` 包含只读历史复原和统计拟合 |

## 派生表

| 文件 | 记录范围 |
|---|---|
| [BY_POINT.csv](BY_POINT.csv) · [SUMMARY.csv](SUMMARY.csv) | 逐起点及六处、各种子、各阶段均值。含起点和 Qmatch |
| [PAIRS.csv](PAIRS.csv) · [EFFECTS.csv](EFFECTS.csv) | 逐起点与分组配对，方向 `arm − against`。`interaction` 等于 $(W-L)-(T-F)$ |
| [GATE.csv](GATE.csv) | `primary=1` 为唯一主检验。V 平均绝对差与接近次数、旧类增益与胜场、测试新类下限、全已见相对 F 的增益共同决定 `joint` |
| [CLIENT_PAIRS.csv](CLIENT_PAIRS.csv) | 逐客户 D 减各对照。`*_n` 为分母，`*_pp` 为准确率百分点差，其余指标为计数差或损失差 |
| [OVERLAP.csv](OVERLAP.csv) | F、W 的四种互斥命中状态。记录 W 独对中保住多少，F 独对中恢复多少，共同命中中丢失多少，共同答错中新答对多少 |
| [HEADROOM.csv](HEADROOM.csv) | 事后分解 D 相对各对照的旧类准确率差。保住原命中和纠正原错误均除以全部旧图数。若纠错数保持不变，挽回对照丢失的全部原命中能提高的上限为 `retention_only_bound_pp`。本表不参与判定 |
| [GEOMETRY.csv](GEOMETRY.csv) · [SPECTRUM.csv](SPECTRUM.csv) | 六处等权几何均值和按每块历史广义特征值从小到大分成四组的能量，每组每块 8 个模式。仅用于解释 |
