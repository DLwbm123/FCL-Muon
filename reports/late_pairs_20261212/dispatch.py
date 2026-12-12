"""One physical device, one fixed clock, one child at a time."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

root = Path.cwd()
archive = Path(os.environ["SOURCE_ARCHIVE"])
cases = [("cifar", 1), ("cifar", 0), ("external", 0),
         ("alpha", 1), ("alpha", 0), ("partial", 1), ("partial", 0),
         ("order", 1), ("order", 0)]
prefix = [9, 8, 8, 4, 4, 4, 4, 4, 4]
jobs = [(1, 9), (0, 10), (1, 10), (2, 10)]
jobs.extend((lane, stage) for stage in range(5, 11) for lane in range(3, 9))
clock = json.loads((root / "clock.json").read_text())


def guard():
    if time.time() >= clock["deadline"] - 180:
        return "time reserve"
    used = int(subprocess.check_output(["du", "-s", "-B1", "."]).split()[0])
    if used >= int(os.environ["STORAGE_LIMIT_BYTES"]) - 1_500_000_000:
        return "allocation reserve"
    if shutil.disk_usage(root).free < 52_000_000_000:
        return "disk reserve"
    return None


def initialize(index):
    import torch
    from research.adamw_t10.storage import save
    lane = root / str(index)
    lane.mkdir(exist_ok=True)
    if (lane / "latest.pt").exists():
        return
    source = archive / str(index)
    checkpoint = torch.load(source / "latest.pt", map_location="cpu", weights_only=False)
    end = prefix[index]
    condition, equal = cases[index]
    if index == 2:
        assert checkpoint["stage"] == end
        assert checkpoint["row"] == json.loads((source / "stage08.json").read_text())
    else:
        assert checkpoint["clock"] == json.loads((archive / "clock.json").read_text())
        assert checkpoint["identity"]["method"] == f"performance_{condition}_{equal}"
        state = checkpoint["state"]
        assert state["task"] == end and state["history"].committed == set(range(end))
        if index == 1:
            assert (state["phase"], state["round"], state["next_client"]) == ("clients", 3, 6)
        else:
            assert state["phase"] == "task_start"
        checkpoint["clock"] = clock
    for stage in range(1, end + 1):
        path = source / f"stage{stage:02}.json"
        row = json.loads(path.read_text())
        assert row["stage"] == stage and row["seed"] == (1 if index < 3 else 2)
        if index != 2:
            assert row["counts"] == state["scores"][stage]
        shutil.copyfile(path, lane / path.name)
    save(lane, lane / "latest.pt", checkpoint)
    print("imported", index, end, time.time())


def run(index, stage):
    lane = root / str(index)
    source = os.environ["REF1" if index < 3 else "REF2"]
    condition, equal = cases[index]
    env = dict(os.environ, STUDY_ROOT=source, TORCH_HOME=source + "/cache", TMPDIR=str(lane),
               RUN_SEED="1" if index < 3 else "2", CONDITION=condition, WRITE_VARIANT=str(equal),
               CAP=str(stage))
    script = "../reference.py" if index == 2 else "../entry.py"
    with (lane / "run.log").open("a") as log:
        child = subprocess.Popen([sys.executable, script], cwd=lane, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
    (lane / "pid").write_text(str(child.pid))
    print("start", time.time(), index, stage, child.pid)
    try:
        while child.poll() is None:
            reason = guard()
            if reason:
                raise SystemExit(reason)
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                continue
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    print("exit", time.time(), index, stage, child.returncode)
    if child.returncode or not (lane / f"stage{stage:02}.json").is_file():
        raise RuntimeError(f"lane {index} failed before verified T{stage}")


def check_pair(index, stage):
    if index in (1, 4, 6, 8):
        lane = root / str(index)
        # CIFAR T9 for the first arm predates this queue and may not yet be imported.
        source = archive if stage <= prefix[index - 1] else root
        pair = source / str(index - 1) / f"stage{stage:02}.json"
        a = json.loads(pair.read_text())
        b = json.loads((lane / pair.name).read_text())
        assert (a["arm"], b["arm"]) == ("equal", "adamw")
        assert all(a[k] == b[k] for k in ("seed","condition","stage","roster","visits","local_steps"))
        assert all(a["counts"][k] == b["counts"][k] for k in ("samples","old_n","new_n"))
        print("verified", index, stage)


if __name__ == "__main__":
    lock = (root / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"
    for index, stage in jobs:
        if (root / str(index) / f"stage{stage:02}.json").exists():
            check_pair(index, stage)
            continue
        while True:
            reason = guard()
            if reason:
                raise SystemExit(reason)
            free = subprocess.check_output(["nvidia-smi", "-i", "7", "--query-gpu=memory.free",
                                            "--format=csv,noheader,nounits"])
            if int(free) >= (24000 if index == 2 else 10000):
                break
            time.sleep(45)
        initialize(index)
        run(index, stage)
        check_pair(index, stage)
    print("complete", time.time())
