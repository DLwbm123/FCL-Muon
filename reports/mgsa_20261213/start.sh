#!/usr/bin/env bash
set -eu
: "${LAST:?}" "${PRIOR:?}" "${ENDPOINTS:?}" "${ROUND_ARCHIVE:?}" "${MIRROR:?}" "${SOURCE_ARCHIVE:?}" "${ARCHIVED_PYTHONPATH:?}" "${PYTHON_BIN:?}"
# The input paths describe completed studies. This evaluation has its own clock.
unset LIMIT_UTC
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
PYTHON_BIN=python
export PYTHONPATH="$PWD:$LAST:$PRIOR:$ENDPOINTS:$ROUND_ARCHIVE:$MIRROR:$SOURCE_ARCHIVE:$SOURCE_ARCHIVE/vendor:$SOURCE_ARCHIVE/code:$ARCHIVED_PYTHONPATH"
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 ARM=rrs_shared HF_HUB_OFFLINE=1
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=5000000000 TMPDIR="$PWD"
export CUDA_CACHE_PATH="$PWD/cache" TORCH_EXTENSIONS_DIR="$PWD/extensions"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
test "$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 13000
test -f "$LAST/probe.py" && test -f "$PRIOR/evaluate.py" && test -f "$ENDPOINTS/main.py" && test -f "$ROUND_ARCHIVE/run.py" || exit 3
test ! -f run.pid || ! kill -0 "$(cat run.pid)" 2>/dev/null || exit 2
remaining=$("$PYTHON_BIN" - <<'PY'
import time, json, shutil
from safety import guard, ROOT
path = ROOT / "clock.json"
if not path.exists():
    now = time.time()
    with path.open("x") as f:
        json.dump(dict(started=now, deadline=now+43200, free_start_bytes=shutil.disk_usage(ROOT).free), f)
guard()
print(int(json.loads(path.read_text())["deadline"]-time.time())-60)
PY
)
test "$remaining" -gt 180
nohup timeout -k 25 "$remaining" "$PYTHON_BIN" trial.py </dev/null >>run.log 2>&1 &
echo $! > run.pid
