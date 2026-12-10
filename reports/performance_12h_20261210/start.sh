set -eu
export PYTHONPATH="$PWD:$PWD/vendor:$PWD/code:${ARCHIVED_PYTHONPATH:?}"
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 ARM=rrs_shared HF_HUB_OFFLINE=1
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=18000000000
: "${REF1:?CIFAR archive}" "${REF2:?ImageNet-R archive}" "${PYTHON_BIN:?pinned interpreter}"
export REF1 REF2
if [ ! -e clock.json ]; then python -c 'import json,time,shutil; t=time.time();json.dump(dict(started=t,deadline=t+43200,free_start_bytes=shutil.disk_usage(".").free),open("clock.json","x"))'; fi
remaining=$(python -c 'import json,time;print(int(json.load(open("clock.json"))["deadline"]-time.time())-25)')
test "$remaining" -gt 120
nohup timeout -k 20 "$remaining" "$PYTHON_BIN" dispatch.py </dev/null >queue.log 2>&1 &
echo $! > pid
