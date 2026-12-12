set -eu
: "${SOURCE_ARCHIVE:?}" "${REF1:?}" "${REF2:?}" "${ARCHIVED_PYTHONPATH:?}" "${PYTHON_BIN:?}"
export CUDA_VISIBLE_DEVICES=7 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$PWD:$SOURCE_ARCHIVE/vendor:$SOURCE_ARCHIVE/code:$ARCHIVED_PYTHONPATH"
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 ARM=rrs_shared HF_HUB_OFFLINE=1
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=18000000000 TMPDIR="$PWD"
if [ ! -e clock.json ]; then
    "$PYTHON_BIN" - <<'PY'
import json, time, shutil
t = time.time()
with open("clock.json","x") as handle:
    json.dump(dict(started=t, deadline=t+85500, free_start_bytes=shutil.disk_usage(".").free), handle)
PY
fi
remaining=$("$PYTHON_BIN" -c 'import json,time;print(int(json.load(open("clock.json"))["deadline"]-time.time())-50)')
test "$remaining" -gt 180
nohup timeout -k 30 "$remaining" "$PYTHON_BIN" dispatch.py </dev/null >>queue.log 2>&1 &
echo $! > pid
