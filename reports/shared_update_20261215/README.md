# One shared rank-limited update in synchronous federated class-incremental learning

[实验前协议](PROTOCOL_ZH.md) · [统计口径](analysis_notes.md) · [推导与反例](BOUND_ZH.md) · [结果](RESULTS_ZH.md)

The two streams in this folder have different prerequisites. The public CSVs reproduce the aggregate analysis without images or checkpoints. Repeating the model intervention additionally requires the original ImageNet-R data and the private paired archives. Test outcomes are excluded from every candidate construction. These starts had been used in earlier studies.

## Reproduce the tabular analysis

Use Python 3.12 with NumPy and SciPy. From this folder, the following writes to a separate directory and leaves the published inputs unchanged.

~~~sh
mkdir -p check
python -B - <<'PY'
from pathlib import Path
import shutil
from solver import checks
from report import summarize, NAMES
from diagnose import diagnose
checks()
out=Path('check')
for n in NAMES:
    name=n.upper()+'.csv'
    shutil.copyfile(name,out/name)
summarize(out,out)
diagnose(out)
PY
~~~

The nine inputs are BOUNDS, GEOMETRY, PRED, DUAL, LOCK, CLIENTS, FLOW, CHECK and END. No raw gradients, matrices, filenames, sample identifiers, labels, or predictions are needed to reproduce the tables. The geometry itself is measured by the original solver and cannot be reconstructed from counts.

- BOUNDS has the unscaled solutions. Its R and J rows describe R0 and J0, respectively. For M, the simplex weight is prescribed, so its bound need not be tight. The spectral gap is the smallest layerwise cutoff difference divided by the largest singular value in that layer.
- GEOMETRY describes the actual FP32 deployment of each candidate. Ratios divide by the same first-round FedAvg. The operator ratio is the **largest** ratio across layers. Historical Frobenius ratios use the full layer stack. Angles are in degrees, with small nonzero roundoff possible even for the reference basis. The residual measures the fraction of the unorthogonalized top-64 generalized eigenspace matrix outside the constructed pool in Frobenius norm.
- DUAL contains two simplex vectors, the one used for the bound and the one used for the feasible direction. PRED evaluates every deployed candidate on the **real** clients' original training probes. The individual scale is the best private first-order change if that client could spend the whole shared spectral budget.
- LOCK records Q counts before reading validation or test images. CHECK and END record reference replication, fitting and restoration diagnostics. PEAK bytes in CHECK refer to the maximum allocated by PyTorch in the process up to that point. The zero train-step count excludes new local optimization. The temporary probes use backward passes.
- CLIENTS uses one row per seed, stage, head, arm and anonymous partition slot. Prefixes q, v, old and new denote training probes, independent training holdout and the two test groups. All groups compete against all seen classes. "within" counts true-group-only hits. "stolen" counts within hits lost to the other group. "cross" counts all predictions in the opposite group. "margin" is the mean true-class logit minus the largest logit of the opposite group. "R" is the decrease from the zero update in the softplus of the opposite log-sum-exp minus the true logit. The old and new test partitions are used to sum counts. They need not describe the past data of the corresponding participating client.
- FLOW uses only the fixed head and V. "learned" counts images missed at the start but correct after that client's own saved local training. "learn_rescued" counts those additionally missed by FedAvg and now correct. "learn_extra_lost" counts previously retained local gains now missed.

The derived tables are [CERTIFICATE](CERTIFICATE.csv), [RANKING](RANKING.csv), [POINTS](POINTS.csv), [WEAKEST](WEAKEST.csv), [CLIENT_PAIRS](CLIENT_PAIRS.csv), [CONTRASTS](CONTRASTS.csv) and [GATE](GATE.csv). Percentage-point changes use unrounded within-point ratios and equal weights across the six starts. The auxiliary [SCALE](SCALE.csv), [HIT_CHANGES](HIT_CHANGES.csv) and [RESCUE](RESCUE.csv) were specified after seeing the first point. They do not change the gates. The scale diagnostic asks whether the single-client optimum alone gives the same rank order as the joint prediction. The slope and residual use only the predicted quantities.

## Rerun the model intervention with the original data

Use the same runtime and archive chain as [the preceding matched-response study](../response_budget_20261214/README.md). Set REF_ROOT to its original run directory containing the six per-point client CSVs. Use its archived path variables including LAST, PRIOR, ENDPOINTS, ROUND_ARCHIVE, MIRROR, SOURCE_ARCHIVE, PREVIOUS, the original paired paths, PYTHON_BIN and ARCHIVED_PYTHONPATH. Use an empty output directory with worker.py, solver.py and start.sh. The launcher checks physical device 7, memory and the shared restart clock. It expects the same private archive layout. Environment files and machine-specific paths are deliberately omitted. The entry points for [archive restoration](../norm_match_20261213/evaluate.py), [proxy heads](../gain_match_20261213/probe.py) and [client training endpoints](../aggregation_20261213/main.py) are part of the same repository.

Start with bash start.sh in the prepared private working directory. Track run.log until both seed-end records and the terminal completion event appear. Then use report.summarize with the raw output folder and a separate output directory, followed by diagnose.diagnose on that directory. Each point's clients file is written last, after validating the three reference arms under both heads. A restart replays the source trajectory, skips complete points and must reproduce any pre-existing candidate locks. The source model, history and statistics are never replaced by a counterfactual candidate.

## Communication and interpretation

A dense FP32 probe in 12 layers with two 768 by 64 matrices per layer costs 4,718,592 bytes per client, or 47,185,920 bytes for ten clients. Sending the full 12 by 768 by 64 pool once costs 2,359,296 bytes per recipient, or 23,592,960 bytes in ten separate copies. This gives 70,778,880 extra logical bytes per point for one proposed direction under that accounting. A client already holding the original basis could reconstruct the first half with the specified orthogonalization if numerically synchronized. These are payload counts, excluding the temporary LDA, any additional synchronization, the original uploads and broadcasts, the final deployment and protocol overhead. They are not network measurements. The different controls reuse server-side records or construct centralized diagnostic partitions. Repartitioning samples across clients is not a distributed training procedure. No privacy guarantee follows from excluding stored historical images. A client's aggregate gradient can expose information about its training examples.
