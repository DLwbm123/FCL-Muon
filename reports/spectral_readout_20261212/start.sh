set -eu
: "${SOURCE_ARCHIVE:?}" "${PYTHON_BIN:?}" "${ARCHIVED_PYTHONPATH:?}" "${LIMIT_UTC:?}" "${ENTRY:?}" "${SLOT:?}"
export PYTHONPATH="$PWD:$SOURCE_ARCHIVE:$SOURCE_ARCHIVE/vendor:$SOURCE_ARCHIVE/code:$ARCHIVED_PYTHONPATH"
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 ARM=rrs_shared HF_HUB_OFFLINE=1
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=14000000000 TMPDIR="$PWD"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=""
if [ "${GPU:-0}" = 1 ]; then
    export CUDA_VISIBLE_DEVICES=7
    test "$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 13000
fi
if [ ! -f clock.json ]; then
    "$PYTHON_BIN" - <<'PY'
import json, os, time, shutil
t = time.time()
with open("clock.json","x") as handle:
    json.dump(dict(started=t, deadline=min(t+85200, float(os.environ["LIMIT_UTC"])),
                   free_start_bytes=shutil.disk_usage(".").free), handle)
PY
fi
remaining=$("$PYTHON_BIN" -c 'import json,time,safety;safety.guard();print(int(json.load(open("clock.json"))["deadline"]-time.time())-50)')
if [ "$ENTRY" = endpoint ]; then
    remaining=$("$PYTHON_BIN" - "$remaining" <<'PYCODE'
from pathlib import Path
import sys, time
stop=Path('endpoint_stop')
if not stop.exists():
    with stop.open('x') as f:
        f.write(str(time.time()+3600))
print(min(int(sys.argv[1]),int(float(stop.read_text())-time.time())-50))
PYCODE
)
fi
test "$remaining" -gt 180
test ! -f "$SLOT.pid" || ! kill -0 "$(cat "$SLOT.pid")" 2>/dev/null || exit 2
nohup timeout -k 25 "$remaining" "$PYTHON_BIN" "$ENTRY.py" </dev/null >>"$SLOT.log" 2>&1 &
echo $! > "$SLOT.pid"
