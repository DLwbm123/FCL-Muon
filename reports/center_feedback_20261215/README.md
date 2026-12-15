# Feedback through shared class centers

[Protocol](PROTOCOL_ZH.md) · [Numerical checks](NUMERICS_ZH.md) · [Derivation and communication](DERIVATION_ZH.md) · [Results](RESULTS_ZH.md)

This is a screening study on training data. It does not load official test images, optimize the clients again, change the primary trajectory, or estimate ten-stage accuracy. The intervention uses the original historical scatter and the current P scatter to define a precision at zero step, computes the derivative of a signed classification distance with that fixed metric and moving centers, then evaluates the real recomputed classifier. The earlier fixed-head reference and D control still use their archived construction.

## Reproduce the analysis

Python 3.12 with the standard library suffices for the published scalar tables. Run the following in this directory.

~~~sh
python -B - <<'PY'
from pathlib import Path
import shutil
from summarize import NAMES, summarize
from audit import audit
out=Path('check')
out.mkdir(exist_ok=True)
for tag in NAMES:
    fn=tag.upper()+'.csv'
    shutil.copyfile(fn,out/fn)
summarize(out,out)
audit(out,out)
PY
~~~

With PyTorch installed, run the self-test in [centers.py](centers.py) by importing and calling its selftest function. The feature derivative check and the class aggregation identity use float64. The runner receives each simulated client's coefficient matrix in float32 and adds the client contributions in float64. The query and support terms are separated for the ablations.

For the actual interventions use the same author archives as [the dual-budget study](../bounded_update_20261215/README.md). Set SECOND to that study's completed private run folder and FIRST to the private first-study folder. Retain the prerequisite variables of both studies and the original Python environment. Place [worker.py](worker.py), [centers.py](centers.py) and [start.sh](start.sh) in a new output directory. Run the launch script with bash. The original archive paths and images are required and are intentionally excluded. After checking the completion event and both end records, call summarize with the private scalar directory and a separate public output directory. Publish only the tables, documents and public programs.

## Inputs

- [CHECK](CHECK.csv) records maximum discrepancies, source query geometry, the sum of the gradient vectors under a common translation, the two-sided derivative check, coefficient cosines, relative norms and test counters. The compact error compares a 20+1+64 row exchange with the explicit transposed center response. The backward batch count refers to the extra probe code for all arms together. The D reference has a separate backward pass.
- [GEOMETRY](GEOMETRY.csv) gives the real physical-norm and historical ratios. The gain fields are inner products of the corresponding training-side coefficients with the actual deployed update. [BOUNDS](BOUNDS.csv) gives the bound on each arm's own normalized optimization problem. D uses a minimum improvement over F. The remaining arms use a single sample-weighted objective. Their normalized certificate values are not accuracy estimates.
- [LOCK](LOCK.csv) contains the Q evaluation and center check written before access to V. [CLIENTS](CLIENTS.csv) contains anonymous client totals. Fields named utility, mean distance, nearest old and ties apply to the rebuilt head. Negative loss in earlier work addressed old competition only. Here utility uses the nearest standardized boundary across all incorrect classes. [END](END.csv) verifies the original trajectories after each intervention has been discarded.

## Derived tables

- [POINTS](POINTS.csv) pools images within each start. [PAIR](PAIR.csv) subtracts each control from H at each start. [CONTRASTS](CONTRASTS.csv) averages the percentage-point differences equally over starts and sums count differences. Positive values of stolen represent an increase in cases with a correct current-only answer but an incorrect old-class prediction.
- [ESTIMATE](ESTIMATE.csv) compares the H linear prediction with observed utility changes from zero step. Q uses P to build the head, V uses all of S. Rebuilding also changes the precision. Comparisons between those conditions involve both the evaluation set and the fitted classifier.
- [TRANSFER](TRANSFER.csv) records predicted and observed H changes, matched gains and losses against F and the feasible H score minus the upper bound for the same objective in R. [ORDER_PAIRS](ORDER_PAIRS.csv) and [ORDERING](ORDERING.csv) are supplementary checks by [audit.py](audit.py). They compare the six new roles H, Z, L, S, W and R within a start. The scores give 1 for a correct ordering, 0 for the opposite, and half credit for predictor ties. They exclude outcome ties and average over starts with at least one comparison. Comparisons share both samples and arms. These checks are descriptive and do not enter the protocol gates. The comparison set differs from the preceding studies.
- [CONVERSION](CONVERSION.csv) decomposes the change in current-class hits lost to old labels. One term is due to the change in the number of within-current hits, the other to the change in the conditional error rate among such hits. Both terms use symmetric averages. This accounting identity is a post-hoc breakdown of the reported counts. It does not identify matched rescues between two non-F arms.
- [figure.py](figure.py) uses Matplotlib to display the V hit counts by start. Run its draw function on the check folder to regenerate the chart.
- [GATE](GATE.csv) lists all prespecified tests. W and R address additional attribution claims. The other rows govern entry into a separate safety study.
