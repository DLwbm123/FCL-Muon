"""Schedule the frozen T5 screen and the protocol-selected follow-up."""

import fcntl
import json
import os
from pathlib import Path
import signal
from statistics import mean
import subprocess
import sys
import time

from research.adamw_t10.storage import allocated, lock, write


def load(path):
    return json.loads(path.read_text())


def compare(stages, reference, arm):
    deltas, old_parts, new_parts = [], [], []
    for stage, baseline in zip(stages, reference, strict=True):
        actual = stage["branch_readouts"][arm]
        expected = baseline["branch_readouts"][arm]
        classes = len(actual["confusion"])
        counts = [sum(row) for row in actual["confusion"]]
        if counts != [sum(row) for row in expected["confusion"]]:
            raise ValueError("Evaluation coverage differs")
        prior, total = sum(counts[:classes-20]), sum(counts)
        old = prior / total * (actual["old_accuracy"] - expected["old_accuracy"]) if prior else 0.0
        new = (total - prior) / total * (actual["new_accuracy"] - expected["new_accuracy"])
        delta = actual["all_seen"] - expected["all_seen"]
        if abs(old + new - delta) > 1e-12:
            raise ValueError("Old/new contribution does not sum to the overall delta")
        deltas.append(delta)
        old_parts.append(old)
        new_parts.append(new)
    return dict(aia_pp=100*mean(deltas), endpoint_pp=100*deltas[-1],
                old_contribution_pp=100*mean(old_parts), new_contribution_pp=100*mean(new_parts))


def main():
    root = Path(os.environ["COHORT_ROOT"])
    with (root/".cohort.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(root)


def supervise(root):
    run = load(root / os.environ.get("RUN_CONFIG", "run.json"))
    a_gpu, b_gpu, c_gpu, d_gpu = run.get("slots", ["0", "1", "2", "3"])
    ref = load(root/"reference.json")
    deadline = run["deadline"]
    live, records = {}, {}
    stop = False
    phase = "screen" if run.get("pilot_only") else "reproduce_t1"

    def on_signal(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    def report(status, reason=None):
        write(root, root/"status.json", dict(status=status, phase=phase, reason=reason,
            lanes=records, started=run["started"], deadline=deadline, updated=time.time()))

    def work(lane):
        return root/lane

    def stage(lane, t):
        path = work(lane)/f"src/reports/rrs_shared/T{t}.json"
        if path.is_file():
            return load(path)
        return None

    def check_resources():
        if stop or time.time() >= deadline - 120:
            raise TimeoutError("Signal or original wall deadline")
        with lock(root):
            if allocated(root) >= 16_000_000_000:
                raise TimeoutError("Frozen storage reserve reached")

    def cycle():
        check_resources()
        for key, (process, folder, n) in list(live.items()):
            code = process.poll()
            if code is None:
                continue
            receipt = folder/"src/reports/rrs_shared"/("COMPLETE.json" if n == 10 else "PREFIX.json")
            valid = code == 0 and receipt.is_file() and load(receipt)["status"] == "completed"
            records[key].update(status="completed" if valid else "failed", exit_code=code, finished=time.time())
            del live[key]
            if not valid and not run.get("pilot_only"):
                raise RuntimeError(f"Worker {key} failed validation, exit {code}")
        report("running")

    def start(lane, n, gpu, resume=False, log_name=None):
        while True:
            cycle()
            free = int(subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=memory.free",
                "--format=csv,noheader,nounits"], text=True).strip())
            if free >= 4096:
                break
            time.sleep(12)
        key = f"{lane}_{n}"
        folder = work(lane)
        env = dict(os.environ, STUDY_ROOT=str(folder), ARM="rrs_shared", STOP_AFTER=str(n),
            CUDA_VISIBLE_DEVICES=run["devices"][gpu], RESUME_WORKER="1" if resume else "0",
            TMPDIR=str(folder/"tmp"), XDG_CACHE_HOME=str(folder/"cache"), TORCH_HOME=str(folder/"cache"))
        with (folder / (log_name or f"output{n}.log")).open("x") as output:
            process = subprocess.Popen([sys.executable,str(root/"entry.py")], cwd=folder, env=env,
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        live[key] = process, folder, n
        records[key] = dict(lane=lane, stages=n, gpu=int(gpu), pid=process.pid, status="running", started=time.time())
        report("running")

    def drain():
        while live:
            time.sleep(12)
            cycle()

    try:
        if run.get("pilot_only"):
            for lane, gpu in run["pilot_only"].items():
                start(lane, 5, gpu)
            drain()
            failures = [key for key, receipt in records.items() if receipt["status"] != "completed"]
            if failures:
                raise RuntimeError("Invalid T5 receipts for " + ", ".join(failures))
            screen = {lane: compare(stage(lane, 5)["stages"], ref["0"][:5], "full")
                      for lane in run["pilot_only"]}
            passed = [lane for lane, result in screen.items() if result["aia_pp"] >= .20 or
                      (result["aia_pp"] >= 0 and result["new_contribution_pp"] >= .30)]
            write(root, root/"decision.json", dict(status="frozen_decision", screen=screen,
                  passed=passed, followup_stages=5))
            report("completed")
            return
        if run.get("resume_control"):
            start("a0", 5, a_gpu, resume=True, log_name="output5b.log")
        else:
            start("a0", 5, a_gpu)
        t1 = stage("a0", 1)
        while t1 is None:
            time.sleep(12)
            cycle()
            t1 = stage("a0", 1)
        if t1["status"]!="evaluated_and_reload_verified" or t1["stages"][0]["branch_readouts"]!=ref["0"][0]["branch_readouts"]:
            raise ValueError("The FedAvg T1 reproduction differed from the archived official readouts")
        write(root,root/"gate1.json",dict(status="passed",raw_aia=t1["branch_raw_AIA"]))
        phase = "screen"
        for lane, gpu in zip(("b0","c0","d0"),(b_gpu,c_gpu,d_gpu),strict=True):
            start(lane, 5, gpu)
        drain()
        control = stage("a0",5)["stages"]
        if any(a["branch_readouts"]!=b["branch_readouts"] for a,b in zip(control,ref["0"][:5],strict=True)):
            raise ValueError("The FedAvg T5 reproduction differed from the archived official readouts")
        screen = {lane:compare(stage(lane,5)["stages"],ref["0"][:5],"full") for lane in ("b0","c0","d0")}
        ranked=sorted(screen,key=lambda lane: -screen[lane]["aia_pp"])
        passed=[lane for lane in ranked if screen[lane]["aia_pp"] >= .20 or
                (screen[lane]["aia_pp"] >= 0 and screen[lane]["new_contribution_pp"] >= .30)]
        winner=(passed or ranked)[0]
        second=next(lane for lane in ranked if lane!=winner)
        seconds=records[f"{winner}_5"]["finished"]-records[f"{winner}_5"]["started"]
        full=bool(passed) and 2*seconds<=14*3600 and 2*seconds+3600<deadline-time.time()
        write(root,root/"decision.json",dict(status="frozen_decision",screen=screen,passed=passed,
            winner=winner,runner_up=second,followup_stages=10 if full else 5,
            predicted_full_seconds=2*seconds,control_through_t5_equal=True))
        phase="followup"
        if full:
            start(winner,10,a_gpu,resume=True)
        start(winner[0]+"1",10 if full else 5,b_gpu)
        start(winner[0]+"2",10 if full else 5,c_gpu)
        if full:
            start(second,10,d_gpu,resume=True)
        drain()
    except Exception as exc:
        for process,_,_ in live.values():
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
        report("failed",str(exc))
        raise
    report("completed")


if __name__=="__main__":
    main()
