#!/bin/bash
set -euo pipefail
umask 077
: "${BASE0:?}" "${BASE1:?}" "${PYTHON_BIN:?}" "${ARCHIVED_PYTHONPATH:?}" "${SCALED:?}"
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export PYTHONPATH="$PWD:$SCALED:$SCALED/code:$ARCHIVED_PYTHONPATH"
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ARM=rrs_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=12000000000 TMPDIR="$PWD"
export TORCH_HOME="$PWD/cache/torch" HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCH_EXTENSIONS_DIR="$PWD/cache/ext" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/compute"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]]
test "$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 13000
test -s reference.csv && test -s "$BASE0/src/runs/rrs_shared/T1.pt" && test -s "$BASE1/src/runs/rrs_shared/T1.pt"
exec 7>queue.lock
flock -n 7 || exit 2
mkdir -p cache/cuda
ulimit -f 1500000
remaining=$(python - <<'PY'
import json, os, shutil, time
from pathlib import Path
from driver import guard
clock = Path("clock.json")
if not clock.exists():
    now = time.time()
    with clock.open("x") as f:
        json.dump(dict(started=now, deadline=min(now+81000, float(os.environ.get("END_BY","inf"))),
                       free_start=shutil.disk_usage(".").free, initial=guard()), f)
guard()
print(int(json.loads(clock.read_text())["deadline"] - time.time()) - 90)
PY
)
test "$remaining" -gt 300
nohup timeout -k 30 "$remaining" python driver.py </dev/null >>queue.log 2>&1 &
echo $! > run.pid
echo "pid $! budget $remaining"
