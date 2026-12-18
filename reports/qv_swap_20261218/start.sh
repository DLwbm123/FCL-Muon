#!/bin/bash
set -euo pipefail
umask 077
: "${PRIOR:?}" "${READOUT:?}" "${PARENT:?}" "${END_BY:?}"
source "$PRIOR/env.sh"
unset LIMIT_UTC
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export PYTHONPATH="$PWD:$PARENT:$READOUT:$PRIOR:$MIRROR:$SOURCE_ARCHIVE:$SOURCE_ARCHIVE/vendor:$SOURCE_ARCHIVE/code:$ARCHIVED_PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export ARM=rrs_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=2500000000 TMPDIR="$PWD" TORCH_HOME="$PWD/runtime"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCH_EXTENSIONS_DIR="$PWD/extensions" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/compute"
export HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache" CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]]
test "$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 4096
test -f "$SOURCE_ARCHIVE/design.py" && test -f PROTOCOL_ZH.md && test -f "$PRIOR/worker.py" && test -f "$MIRROR/heads.py" && test -f "$READOUT/run.py" && test -s "$PARENT/anchors.csv" && test -s "$PARENT/entry.py" || exit 3
exec 7>queue.lock
flock -n 7 || exit 2
mkdir -p cache/cuda runtime
ulimit -f 65536
test -s control.csv || cp "$PRIOR/control.csv" .
remaining=$(python - <<'PY'
import time, json, os, shutil
from limits import ROOT, guard
path = ROOT / 'clock.json'
if not path.exists():
    now = time.time()
    with path.open('x') as f:
        json.dump(dict(started=now, deadline=min(now+10800, float(os.environ["END_BY"])),
                       free_start=shutil.disk_usage(ROOT).free), f)
guard()
print(int(json.loads(path.read_text())['deadline']-time.time())-90)
PY
)
test "$remaining" -gt 180
echo "$$" >run.pid
echo "pid $$ budget $remaining"
exec timeout -k 25 "$remaining" python -B probe.py </dev/null >>run.log 2>&1
