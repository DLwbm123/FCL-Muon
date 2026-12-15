# Constraining every output-direction response

[Protocol](PROTOCOL_ZH.md) · [Derivation](BOUND_ZH.md) · [Results](RESULTS_ZH.md) · [Across all three studies](SUMMARY_ZH.md)

The server reuses the left factor provided by the actual FedAvg of the ten locally trained clients. The two output matrix inequalities permit a low-dimensional convex program on the common input factor. This is an experimental first-round intervention. No cumulative model is trained here.

## Reproduction with public tables

Check out this folder along with its [first](../shared_update_20261215/README.md) and [second](../bounded_update_20261215/README.md) sibling studies. Use Python 3.12 with NumPy and SciPy. Run the following from this folder.

~~~sh
python -B - <<'PY'
import shutil
import sys
from pathlib import Path
from assess import BASE, NAMES, consider, summarize
sys.path.insert(0,str(BASE.parent/'shared_update_20261215'))
from envelope import selftest
from decompose import assemble
from ordering import diagnose
print('Numerical self-test gap',selftest())
print('Training-side criteria',consider(BASE.parent/'bounded_update_20261215'))
out=Path('check')
out.mkdir(exist_ok=True)
for tag in NAMES:
    fn=tag.upper()+'.csv'
    shutil.copyfile(fn,out/fn)
summarize(out,out)
assemble(out,out)
diagnose(out,out)
PY
~~~

The solver is shared with the first study. When running the second study's standalone checks from its own folder, insert the same `sys.path.insert` line after importing BASE and before importing joint, with `import sys` in scope. Otherwise the private environment's module path is absent. The main tables take no dependency on the numerical solver. With Matplotlib installed, `from figure import draw` followed by `draw(out)` also renders the figure in the check directory.

To repeat the intervention with the original author archives, use the second study's private runtime and set SECOND to the completed second working directory. Retain FIRST, REF_ROOT and all its predecessor paths. Place start.sh, worker.py and envelope.py in a fresh output directory and run bash start.sh with the archived environment. The worker loads both earlier frozen solvers and reuses the original read-only first-round runner. The private reference files, data paths and model archives are required and are not published. Check the completion event and both seed-end files before calling assess.summarize with the raw run folder and a separate output path. Recovery, resource reservations and evaluation order follow the [first study](../shared_update_20261215/README.md).

The numerical checks passed on the experiment host with NumPy 1.26.4 and exceptions enabled for invalid results, overflow and division by zero. The small example in `envelope.selftest()` ends with a gap of about 1.63e-5. On a local arm64 build with NumPy 2.2.3 and Accelerate, matrix multiplication emitted floating-point warnings despite the same final example gap. A separate small product with bounded inputs reproduced the warnings and differed from a direct contraction by less than 7e-15 in relative Frobenius norm. The checks on the training host and the tabular analysis are independent of that local build.

## Evidence

The input columns shared with the [second study](../bounded_update_20261215/README.md) have the same units. Arm names refer to this study's protocol. D repeats the preceding primary direction, C is the new primary. P and T change the history constraint. R fixes the original input subspace. Fs and Ds are physical-norm controls. Dh matches C's total historical response norm. The conditional launch check uses only the preceding training-side certificate.

- [GEOMETRY](GEOMETRY.csv) and [LAYERS](LAYERS.csv) measure the deployed updates. The matrix excess is the largest positive eigenvalue of the difference divided by the reference matrix's largest eigenvalue for that layer. This is an absolute tolerance normalized by the reference spectral scale. It is not a bound on a relative error in a null direction.
- [BOUNDS](BOUNDS.csv) and [DUAL](DUAL.csv) refer to each arm's own gradient and objective. The M objective uses fixed sample proportions. [PRED](PRED.csv) always evaluates the original real-client margins. The certificate compares C's feasible worst improvement over F to R's upper bound.
- [LOCK](LOCK.csv), [CHECK](CHECK.csv) and [END](END.csv) log the pre-evaluation locks, the three reference controls, and restoration of the original path. [CLIENTS](CLIENTS.csv) and [FLOW](FLOW.csv) are de-identified client counts and continuous summaries. The fixed head uses P. The statistical head uses the original training support for V and test, and only P for the auxiliary Q comparison.
- [CERTIFICATE](CERTIFICATE.csv), [POINTS](POINTS.csv), [CONTRASTS](CONTRASTS.csv), [CLIENT_PAIRS](CLIENT_PAIRS.csv), [WEAKEST](WEAKEST.csv), [RESCUE](RESCUE.csv) and [GATE](GATE.csv) are derived from the ten input tables. Accuracy changes are percentage points, averaged equally across six starts. The minimum over clients, the training-side tracked client and the two-smallest-client sensitivity analysis are reported separately. Client membership is defined by this task's split.

## Supplementary decomposition

[decompose.py](decompose.py) reads the anonymized client counts from all three studies. The repeated F and D records must agree in each slot. [DECOMPOSITION.csv](DECOMPOSITION.csv) records the two exact accounting identities at each starting point. The change in correct predictions equals the change in within-group hits plus the reduction in hits lost to the opposite group. It also equals the change in retained starting hits plus the change in corrected starting errors. Positive competition entries therefore mean fewer losses to the other group. The old and new contributions to overall accuracy use the total number of test images at that point. The margin counts refer to slots with an increase in their own mean current-class margin against previous classes. They do not count images.

[BY_STAGE.csv](BY_STAGE.csv) sums counts and averages columns ending in `_pp` across the two seeds for each stage or across all six points for `mean`. A pooled hit change divided by a pooled sample count may differ from those means. These tables explain the decisions after the fact. They do not add any promotion criteria.

The [ordering diagnostic](ordering.py) compares all pairs of the same eight roles in each study. They are F, that study's primary, R, M, S, N, I and L. The first study's linear signal is the worst normalized absolute score. The other two use the worst normalized surplus over F. For each temporary head, the four Q signals are mean true-versus-strongest-old margin, negative loss against all old competitors, all-class hits, and current-class-only hits. The loss is the negative log probability of the true class against the old classes **only**. Other new classes do not enter that loss.

[ORDER_PAIRS.csv](ORDER_PAIRS.csv) contains the sign of each A-minus-B training-side comparison and the corresponding differences in rebuilt V hits, internal hits and reductions in stolen hits. No test accuracy is used. [ORDERING.csv](ORDERING.csv) separates comparisons with F from the remaining pairs, discards ties in the indicated outcome, and scores a correct order as 1, a forecast tie as 0.5 and an inversion as 0. Starts with no untied outcomes are excluded from the per-start mean and their number is recoverable from the reported count. The same variants, clients and images occur in many pairs. This is a descriptive check on previously inspected endpoints, with no independent-pair significance claim, fitted calibration or post-hoc winner selection.

The [capacity table](CAPACITY.csv) uses feasible objective values before FP32 serialization and independent dual bounds from both studies. Each ratio with a suffix of upper divides the numerator's upper bound by the denominator's positive feasible value. The denominator in the lower ratio is an upper bound. This bounds possible linearized gains for the fixed probes. No such ordering is implied for accuracy.

## What would have to be transmitted

Each client can send one normalized projected matrix of shape 32 by 64 in each of 12 layers. The present simulation applies the projection in FP64, which gives 196,608 bytes per client or 1,966,080 bytes for ten. The per-client scale can be included as a further eight bytes for diagnostics. In FP32 the matrices would occupy 98,304 bytes per client, but quantizing these coefficients was not evaluated. The full 1536 by 64 FP32 gradients in the previous design cost 4,718,592 bytes per client. The new left mapping and the individual scale still use the full gradients locally.

A conservative direct downlink would send the pool in FP32 (2,359,296 bytes), F's two stacked output factors in FP32 (2,359,296 bytes), the 12 projected historical matrices in FP64 (393,216 bytes), and 12 layer scales in FP64 (96 bytes) per client. A client knowing the existing RRS basis can form its projection. FP64 projection arithmetic and any additional shared coordinates must be numerically synchronized. The temporary classification head, broadcast of the final model, the original exchanges, metadata, synchronization and network overhead are outside this accounting. No reduction in end-to-end network traffic or privacy guarantee has been established. The simulator holds the training-side derivatives in memory to evaluate the full-gradient control and verify the low-dimensional predictions. Individual gradients, matrices, images and sample-level predictions are not exported.
