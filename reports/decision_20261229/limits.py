"""Bounded experiment, anchored at the initial start across retries."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT=Path(os.environ['COHORT_ROOT']).resolve()


def guard():
    clock=json.loads((ROOT/'clock.json').read_text())
    if time.time()>=clock['deadline']-180:
        raise TimeoutError('time reserve')
    used=int(subprocess.check_output(['du','-s','-B1','.'],cwd=ROOT).split()[0])
    if used>=clock['cap']-1_500_000_000 or shutil.disk_usage(ROOT).free<52_000_000_000:
        raise OSError('allocation reserve')
    return used


def save(name,value):
    guard()
    path=ROOT/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=1))
    tmp.replace(path)
