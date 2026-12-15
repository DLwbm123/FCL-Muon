# Physical step and historical response constraints

[Protocol](PROTOCOL_ZH.md) · [Mathematical formulation](BOUND_ZH.md) · [Results](RESULTS_ZH.md)

This is a conditional follow-up to [the six signed-margin starts](../shared_update_20261215/README.md). It preserves the original split, archived model restoration, reference F, individual scales, signed probes, controls, readouts and sample-level pairing. It does not train new client models or change the default method. This is endpoint development on previously studied splits.

## Reproduction

Check out both sibling directories in the same tree. Python 3.12, SciPy and NumPy suffice for the scalar summaries. The public evidence does not require downloading the training set.

~~~sh
python -B - <<'PY'
import shutil
from pathlib import Path
from tables import BASE, NAMES, consider, summarize
from joint import selftest
assert selftest()
print('First study launch conditions',consider(BASE.parent/'shared_update_20261215'))
out=Path('check')
out.mkdir(exist_ok=True)
for tag in NAMES:
    fn=tag.upper()+'.csv'
    shutil.copyfile(fn,out/fn)
summarize(out,out)
PY
~~~

For a rerun of the model intervention, use the same private source and environment paths as the previous study. Set FIRST to the completed private run of that study, including its two seed-end files, client CSVs, worker.py and solver.py. Keep REF_ROOT pointing to the earlier response-budget study. Place this folder's start.sh, worker.py and joint.py in a new working directory. Invoke bash start.sh there with the archived environment. The script checks the physical device, free memory, required input files and a restart-safe deadline. Only run on a system with the authorized assets and matching setup. The worker imports the first study under a separate module name, uses its frozen support-query split and readouts, and replaces the candidate construction and reference checks in memory for this process. It never writes to the other runs. A completion event, six client CSVs and both end CSVs are required. Call tables.summarize with the run directory and a separate output directory to obtain the public tables.

## Fields

- [BOUNDS](BOUNDS.csv) contains a feasible value and a dual upper bound for each of the nine new arms. The offset is the FedAvg prediction for D, R, U and the four counterfactual probe arms. B uses absolute normalized gains. M reports the sample-weighted utility. Objectives with different offsets or gradients should not be subtracted as if they measured the same quantity. The value used for the gap after any fallback is deployed_lower. The solver flag records the optimizer exit and does not certify optimality.
- [DUAL](DUAL.csv) records the scalar client weights, individual scales and predicted values for that run's own probes. [PRED](PRED.csv) scores every arm on the actual original client probes, including controls whose objectives differ.
- [GEOMETRY](GEOMETRY.csv) reports measured step and maximum historical spectral ratios. [LAYERS](LAYERS.csv) reports squared physical and historical energy, the largest and 32nd singular values in normalized historical coordinates, and modes within 0.0001 of the spectral limit for each layer. For U, the near_cap column includes violations above 1. U is a control without the historical constraint.
- [LOCK](LOCK.csv), [CHECK](CHECK.csv) and [END](END.csv) record pre-evaluation locks, reference checks and original trajectory restoration. [CLIENTS](CLIENTS.csv) and [FLOW](FLOW.csv) have the [first study's field definitions](../shared_update_20261215/README.md).
- [CERTIFICATE](CERTIFICATE.csv) compares the B minimum to J, counts actual margin changes for D against F and includes D's lower bound less R's upper bound. A positive value for the latter is a certificate of additional linear gain from relaxing the basis for the same offset and constraints.
- [POINTS](POINTS.csv), [CONTRASTS](CONTRASTS.csv), [CLIENT_PAIRS](CLIENT_PAIRS.csv), [WEAKEST](WEAKEST.csv), [RESCUE](RESCUE.csv) and [GATE](GATE.csv) use equal weight across the six starts after computing each start's statistics. Changes in accuracy are percentage points. The weakest tracked slot is selected using F's training-side predicted fraction. The minimum over slots and the smaller-sample sensitivity analysis are separate columns. None of these tables is a multi-stage training trajectory.

The proposal needs the same additional client information as the preceding joint direction, including a full candidate-space training derivative per client. Projected FP32 gradient payloads alone amount to 47,185,920 bytes for ten clients per round. The candidate-space downlink would add 23,592,960 bytes in ten separate copies, excluding temporary readout distribution, the original data exchange and network overhead. Only this payload estimate is reported. No privacy claim is made.
