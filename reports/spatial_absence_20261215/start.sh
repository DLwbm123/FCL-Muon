#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${PYTHON_BIN:?}" "${MIRROR:?}" "${SOURCE_ARCHIVE:?}" "${ARCHIVED_PYTHONPATH:?}" "${PREVIOUS:?}"
unset LIMIT_UTC
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export PYTHONPATH="$PWD:$MIRROR:$SOURCE_ARCHIVE:$SOURCE_ARCHIVE/vendor:$SOURCE_ARCHIVE/code:$ARCHIVED_PYTHONPATH"
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ARM=rrs_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=5000000000 TMPDIR="$PWD"
export TORCH_HOME="$PWD/runtime" HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCH_EXTENSIONS_DIR="$PWD/extensions" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/compute"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]]
test "$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 24000
case "${1:-1}" in
  1) entry=stage.py ;;
  2) entry=measurements.py ;;
  3) entry=verify.py ;;
  *) exit 2 ;;
esac
test -e "$entry"
test ! -f "$1.pid" || ! kill -0 "$(cat "$1.pid")" 2>/dev/null || exit 2
remaining=$(python -B - <<'PY'
import time,json,shutil,subprocess,os
from safety import ROOT,guard
f=ROOT/'clock.json'
if not f.exists():
    now=time.time()
    with f.open("x") as out:
        json.dump(dict(started=now,deadline=now+5400,free_start_bytes=shutil.disk_usage(ROOT).free),out)
guard()
print(int(json.loads(f.read_text())['deadline']-time.time())-45)
PY
)
test "$remaining" -gt 180
nohup timeout -k 20 "$remaining" python -B "$entry" </dev/null >>"$1.log" 2>&1 &
echo $! > "$1.pid"
ps -p $! -o pid,ppid,cmd
