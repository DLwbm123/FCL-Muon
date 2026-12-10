import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


root = Path.cwd()
clock = json.loads((root/'clock.json').read_text())
cases = [('cifar', 1), ('cifar', 0), ('external', 0),
         ('alpha', 1), ('alpha', 0), ('partial', 1), ('partial', 0),
         ('order', 1), ('order', 0)]
queue = [(i, 3) for i in range(9)]
queue += [(i, 5) for i in range(3)] + [(i, 4) for i in range(3, 9)]
queue += [(i, t) for t in range(6, 11) for i in range(3)]
active = {}
failed = set()


def guard():
    usage = int(subprocess.check_output(['du', '-s', '-B1', '.']).split()[0])
    return usage < 16_500_000_000 and shutil.disk_usage(root).free > 50_000_000_000


try:
    while (queue or active) and time.time() < clock['deadline'] - 120 and guard():
        for gpu, (proc, i, cap) in list(active.items()):
            code = proc.poll()
            if code is not None:
                del active[gpu]
                print('exit', time.time(), gpu, i, cap, code, flush=True)
                if code or not (root/str(i)/f'stage{cap:02}.json').exists():
                    failed.add(i)
        for gpu in (6, 7):
            if gpu in active:
                continue
            free = int(subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                                                '--format=csv,noheader,nounits'], text=True).strip())
            if free < 6500:
                continue
            for item in list(queue):
                i, cap = item
                lane = root/str(i)
                if i in failed or (lane/f'stage{cap:02}.json').exists():
                    queue.remove(item)
                    continue
                if any(a[1] == i for a in active.values()):
                    continue
                if any(other_i == i and other_cap < cap for other_i, other_cap in queue):
                    continue
                condition, equal = cases[i]
                lane.mkdir(exist_ok=True)
                source = os.environ['REF1' if i < 3 else 'REF2']
                env = dict(os.environ, STUDY_ROOT=source, CUDA_VISIBLE_DEVICES=str(gpu),
                           RUN_SEED='1' if i < 3 else '2', WRITE_VARIANT=str(equal),
                           CONDITION=condition, CAP=str(cap), TMPDIR=str(lane), TORCH_HOME=source+'/cache')
                script = '../reference.py' if i == 2 else '../entry.py'
                with (lane/'run.log').open('a') as log:
                    child = subprocess.Popen([sys.executable, script], cwd=lane, env=env,
                                             stdout=log, stderr=subprocess.STDOUT)
                active[gpu] = child, i, cap
                (lane/'pid').write_text(str(child.pid))
                print('start', time.time(), gpu, i, cap, child.pid, flush=True)
                queue.remove(item)
                break
        if active or queue:
            time.sleep(15)
finally:
    for proc, _, _ in active.values():
        if proc.poll() is None:
            proc.terminate()
    for proc, _, _ in active.values():
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
    print('stop', time.time(), sorted(failed), flush=True)
