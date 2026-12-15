#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${LAST:?}" "${PRIOR:?}" "${ENDPOINTS:?}" "${ROUND_ARCHIVE:?}" "${MIRROR:?}" "${SOURCE_ARCHIVE:?}" "${ARCHIVED_PYTHONPATH:?}" "${PYTHON_BIN:?}"
test -s centers.py && test -s worker.py || exit 4
unset LIMIT_UTC
ulimit -f 98304
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export PYTHONPATH="$PWD:$SECOND:$FIRST:$LAST:$PRIOR:$ENDPOINTS:$ROUND_ARCHIVE:$MIRROR:$SOURCE_ARCHIVE:$SOURCE_ARCHIVE/vendor:$SOURCE_ARCHIVE/code:$ARCHIVED_PYTHONPATH"
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 ARM=rrs_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=5000000000 TMPDIR="$PWD"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCH_EXTENSIONS_DIR="$PWD/extensions" XDG_CACHE_HOME="$PWD/cache"
export HF_HOME="$PWD/cache/hf" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/compute"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
export DEVICE_UUID="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 13000
test -f "$LAST/probe.py" && test -f "$PRIOR/evaluate.py" && test -f "$ENDPOINTS/main.py" && test -f "$ROUND_ARCHIVE/run.py" || exit 3
for i in 0 1; do
    for t in 02 05 10; do
        test -s "$SECOND/clients_${i}_$t.csv"
        test -s "$FIRST/clients_${i}_$t.csv"
        test -s "$REF_ROOT/clients_${i}_$t.csv"
        test -s "$ENDPOINTS/part_${i}_$t.pt"
        test -s "$PRIOR/clients_${i}_$t.csv" && test -s "$LAST/clients_${i}_$t.csv" || exit 3
    done
done
test -s "$FIRST/end_1.csv" && test -s "$FIRST/end_0.csv" || exit 7
test -s "$SECOND/end_1.csv" && test -s "$SECOND/end_0.csv" || exit 8
exec 7>queue.lock
flock -n 7 || exit 2
mkdir -p cache/cuda
remaining=$(python - <<'PY'
import time, json, shutil
from safety import guard, ROOT
path = ROOT / "clock.json"
if not path.exists():
    now = time.time()
    with path.open("x") as f:
        json.dump(dict(started=now, deadline=now+28800, free_start_bytes=shutil.disk_usage(ROOT).free), f)
guard()
print(int(json.loads(path.read_text())["deadline"]-time.time())-60)
PY
)
test "$remaining" -gt 180
nohup timeout -k 25 "$remaining" python worker.py </dev/null >>run.log 2>&1 &
echo $! > run.pid
echo "pid $! budget $remaining"
