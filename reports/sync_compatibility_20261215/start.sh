#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${MIRROR:?}" "${SOURCE_ARCHIVE:?}" "${PYTHON_BIN:?}" "${ARCHIVED_PYTHONPATH:?}" "${PREVIOUS:?}" "${ARCHIVE:?}" "${SCALED:?}"
unset LIMIT_UTC
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export PYTHONPATH="$PWD:$MIRROR:$SOURCE_ARCHIVE:$SOURCE_ARCHIVE/vendor:$SOURCE_ARCHIVE/code:$ARCHIVED_PYTHONPATH"
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ARM=rrs_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=4000000000 TMPDIR="$PWD"
export TORCH_HOME="$PWD/runtime" HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCH_EXTENSIONS_DIR="$PWD/extensions" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/compute"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]]
test "$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 13000
test -f control.csv && test -f "$MIRROR/heads.py" && test -d "$ARCHIVE/7" || exit 3
exec 7>queue.lock
flock -n 7 || exit 2
mkdir -p cache/cuda runtime
ulimit -f 98304
remaining=$(python - <<'PY'
import time, json, shutil
from limits import guard, ROOT
path=ROOT/'clock.json'
if not path.exists():
    now=time.time()
    with path.open('x') as f:
        json.dump(dict(started=now,deadline=now+43200,free_start=shutil.disk_usage(ROOT).free),f)
guard()
print(int(json.loads(path.read_text())['deadline']-time.time())-75)
PY
)
test "$remaining" -gt 180
nohup timeout -k 25 "$remaining" python worker.py </dev/null >>run.log 2>&1 &
echo $! > run.pid
echo "pid $! budget $remaining"
