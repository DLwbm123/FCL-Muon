#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${BASE0:?}" "${PATH2:?}" "${FIRST:?}" "${BOUND:?}" "${LAST:?}" "${PRIOR:?}" "${ENDPOINTS:?}" "${ROUND_ARCHIVE:?}" "${MIRROR:?}" "${SOURCE_ARCHIVE:?}" "${ARCHIVED_PYTHONPATH:?}" "${PYTHON_BIN:?}"
unset LIMIT_UTC
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export PYTHONPATH="$PWD:$FIRST:$BOUND:$LAST:$PRIOR:$ENDPOINTS:$ROUND_ARCHIVE:$MIRROR:$SOURCE_ARCHIVE:$SOURCE_ARCHIVE/vendor:$SOURCE_ARCHIVE/code:$ARCHIVED_PYTHONPATH"
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 ARM=rrs_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=16000000000 TMPDIR="$PWD"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCH_EXTENSIONS_DIR="$PWD/extensions" XDG_CACHE_HOME="$PWD/cache"
export TORCH_HOME="$PWD/runtime" HF_HOME="$PWD/cache/hf" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/compute"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export DEVICE_UUID="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$DEVICE_UUID"
[[ "$DEVICE_UUID" == GPU-* ]]
test -f "$BASE0/src/runs/rrs_shared/T1.pt" && test -s "$PATH2/factors_10.pt" || exit 3
for f in control.csv prior.csv driver.py step.py study.py post.py "$FIRST/solver.py" "$BOUND/joint.py" "$MIRROR/safety.py"; do test -s "$f"; done
exec 7>queue.lock
flock -n 7 || exit 2
test "$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 16000
mkdir -p cache/cuda runtime
remaining=$(python -B - <<'PY'
import time,json,shutil
from safety import guard,ROOT
path=ROOT/'clock.json'
if not path.exists():
    now=time.time()
    with path.open('x') as f:
        json.dump(dict(started=now,deadline=now+85500,free_start=shutil.disk_usage(ROOT).free),f)
guard()
print(int(json.loads(path.read_text())['deadline']-time.time())-90)
PY
)
test "$remaining" -ge 300
nohup timeout -k 30 "$remaining" python -B driver.py </dev/null >>queue.log 2>&1 &
echo $! > run.pid
echo "pid $! remaining $remaining"
