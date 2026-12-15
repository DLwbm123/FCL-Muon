"""Process-local checks supplement the queue's hard deadline and write limit."""
from pathlib import Path
import json
import shutil
import time

ROOT = Path.cwd()


def guard():
    clock = json.loads((ROOT/'clock.json').read_text())
    if time.time() >= clock['deadline'] - 180:
        raise TimeoutError('save reserve reached')
    used = ROOT.stat().st_blocks*512 + sum(p.lstat().st_blocks*512 for p in ROOT.rglob('*'))
    if used >= 2_500_000_000 or shutil.disk_usage(ROOT).free < 52_000_000_000:
        raise OSError('disk reserve reached')
    return used
