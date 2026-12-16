"""One bounded queue for the four pre-registered trajectories on GPU 7."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path.cwd()


def guard():
    allocated = sum(p.lstat().st_blocks * 512 for p in ROOT.rglob("*") if p.exists())
    if allocated >= 10_000_000_000 or shutil.disk_usage(ROOT).free < 20_000_000_000:
        raise RuntimeError("storage reserve")
    return allocated


def log(*items):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *items, flush=True)


def main():
    deadline = json.loads((ROOT / "clock.json").read_text())["deadline"]
    pending = [i for i in range(4) if not (ROOT / f"done.{i}").exists()]
    running = {}
    failed = []
    last = 0
    while pending or running:
        used = guard()
        for i, proc in list(running.items()):
            if proc.poll() is None:
                continue
            del running[i]
            log("exit", i, proc.returncode, used)
            if proc.returncode:
                failed.append(i)
                pending.clear()
            else:
                (ROOT / f"done.{i}").write_text(str(time.time()))
        if failed and not running:
            raise RuntimeError(("worker failure", failed))
        if pending and len(running) < 2 and time.time() - last >= 35:
            if deadline - time.time() < 900:
                raise TimeoutError("insufficient time")
            free = int(subprocess.check_output(["nvidia-smi", "-i", "7", "--query-gpu=memory.free",
                                                "--format=csv,noheader,nounits"], text=True))
            if free >= 13000:
                i = pending.pop(0)
                lane = ROOT / str(i)
                lane.mkdir(exist_ok=True)
                env = dict(os.environ, STUDY_ROOT=os.environ[f"BASE{i//2}"], TMPDIR=str(lane))
                with (lane / "run.log").open("a") as output:
                    p = subprocess.Popen([sys.executable, "../worker.py"], cwd=lane, env=env,
                                         stdout=output, stderr=subprocess.STDOUT)
                (lane / "pid").write_text(str(p.pid))
                running[i] = p
                log("started", i, p.pid, free, used)
            else:
                log("waiting for memory", free)
            last = time.time()
        if pending or running:
            time.sleep(10)
    log("complete", guard())


if __name__ == "__main__":
    main()
