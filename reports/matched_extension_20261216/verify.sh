#!/bin/bash
set -euo pipefail
umask 077
: "${SYNC_ROOT:?}"
source "$SYNC_ROOT/env.sh"
unset LIMIT_UTC
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export PYTHONPATH="$PWD:$SYNC_ROOT:$MIRROR:$SOURCE_ARCHIVE:$SOURCE_ARCHIVE/vendor:$SOURCE_ARCHIVE/code:$ARCHIVED_PYTHONPATH"
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ARM=rrs_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export COHORT_ROOT="$PWD" STORAGE_LIMIT_BYTES=2500000000 TMPDIR="$PWD"
export TORCH_HOME="$PWD/runtime" HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCH_EXTENSIONS_DIR="$PWD/cache/ext" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/compute"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]]
test "$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 13000
exec 7>review.lock
flock -n 7 || exit 2
mkdir -p cache/cuda runtime
ulimit -f 65536
remaining=$(python - <<'PY'
from pathlib import Path
import json, time, shutil
from limits import guard
root = Path.cwd().parent
assert sum(p.lstat().st_blocks*512 for p in root.rglob("*")) < 8000000000
assert all((root/f"done.{i}").exists() for i in range(4))
if not Path("clock.json").exists():
    shutil.copyfile(root/"clock.json", "clock.json")
guard()
print(int(json.loads(Path("clock.json").read_text())["deadline"] - time.time()) - 90)
PY
)
test "$remaining" -gt 600
nohup timeout -k 30 "$remaining" python review.py </dev/null >>review.log 2>&1 &
echo $! > run.pid
echo "pid $! budget $remaining"
