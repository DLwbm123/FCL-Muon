"""Shared independent limits for all phases and retries in the same root."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(os.environ['COHORT_ROOT']).resolve()


def guard():
    clock = json.loads((ROOT / 'clock.json').read_text())
    if time.time() >= clock['deadline'] - 180:
        raise TimeoutError("time reserve")
    used = int(subprocess.check_output(['du', '-s', '-B1', ROOT]).split()[0])
    if used >= int(os.environ['STORAGE_LIMIT_BYTES']) - 1_500_000_000:
        raise OSError("allocation reserve")
    if shutil.disk_usage(ROOT).free < 52_000_000_000:
        raise OSError("filesystem reserve")
    return used
