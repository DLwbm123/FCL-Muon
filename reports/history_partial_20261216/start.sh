#!/bin/bash
set -euo pipefail
umask 077
: "${PRIOR:?}" "${FORK_ENV:?}" "${END_BY:?}"
source "$PRIOR/env.sh"
export PYTHONPATH="$PWD:$FORK_ENV:$PRIOR:$MIRROR:$SOURCE_ARCHIVE:$SOURCE_ARCHIVE/vendor:$SOURCE_ARCHIVE/code:$ARCHIVED_PYTHONPATH"
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 15000
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=2500000000 TMPDIR="$PWD"
export TORCH_HOME="$PWD/cache/torch" HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCH_EXTENSIONS_DIR="$PWD/cache/ext" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/compute"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ARM=rrs_shared
exec 7>queue.lock
flock -n 7 || exit 2
mkdir -p cache/cuda
ulimit -f 65536
test -f PROTOCOL_ZH.md && test -f "$FORK_ENV/engine.py" || exit 2
test -e control.csv || cp "$PRIOR/control.csv" .
remaining=$(python - <<'PYC'
import json, time, shutil, os
from limits import ROOT, guard
p=ROOT/'clock.json'
if not p.exists():
    start=time.time()
    with p.open('x') as f:
        json.dump(dict(started=start,deadline=min(start+12*3600,float(os.environ["END_BY"])),free_start=shutil.disk_usage(ROOT).free),f)
guard()
print(int(json.loads(p.read_text())['deadline']-time.time())-90)
PYC
)
test "$remaining" -gt 180
nohup timeout -k 25 "$remaining" python run.py </dev/null >>run.log 2>&1 &
echo "$!" >run.pid
echo "pid $! remaining $remaining"
