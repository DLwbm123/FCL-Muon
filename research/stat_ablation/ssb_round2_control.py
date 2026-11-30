"""Execute the frozen consensus precheck and the three registered gates."""

import fcntl
import json
import os
from pathlib import Path
import signal
from statistics import mean, median
import subprocess
import sys
import time

from research.adamw_t10.storage import allocated, lock, write
from .ssb_control import compare


def read(path):
    return json.loads(path.read_text())


def passes_a(result):
    return result["aia_pp"] >= .20 or (result["aia_pp"] >= 0 and result["new_contribution_pp"] >= .30)


def lane_name(arm, seed):
    return f"{arm[-1]}{seed}"


def main():
    root = Path(os.environ["COHORT_ROOT"])
    with (root/".cohort.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(root)


def supervise(root):
    run = read(root/"run.json")
    refs = read(root/"reference.json")
    deadline = run["deadline"]
    live, records, gates = {}, {}, {}
    stopping = False
    phase = "consensus_precheck"

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def status(state, reason=None):
        write(root, root/"status.json", dict(status=state, phase=phase, reason=reason,
              started=run["started"], deadline=deadline, updated=time.time(), lanes=records, gates=gates))

    def check_limits():
        if stopping or time.time() >= deadline-120:
            raise TimeoutError("Original deadline or stop signal")
        with lock(root):
            if allocated(root) >= run["write_stop_bytes"]:
                raise TimeoutError("Frozen storage reserve reached")

    def reports(arm, seed):
        return root/lane_name(arm,seed)/"src/reports/rrs_shared"

    def result(arm, seed, n):
        return read(reports(arm,seed)/f"T{n}.json")

    def checked_compare(arm, seed, n):
        measured = result(arm, seed, n)
        if measured["status"] != "evaluated_and_reload_verified" or measured["task"] != n:
            raise ValueError(f"Missing phased readback certificate for {arm}, seed {seed}, T{n}")
        return compare(measured["stages"], refs[str(seed)][:n], "full")

    def free():
        return {idx.strip(): int(mib) for idx, mib in
                (line.split(",") for line in subprocess.check_output(
                ["nvidia-smi", "-i", ",".join(run["devices"]), "--query-gpu=index,memory.free",
                 "--format=csv,noheader,nounits"], text=True).splitlines())}

    def start(job, slot):
        arm, seed, n = job
        lane = lane_name(arm,seed)
        parent = root/lane
        gpu = run["slots"][slot]
        resume = n == 10
        if resume and not (parent/"src/runs/rrs_shared/T5.pt").is_file():
            raise ValueError("T10 continuation requires the validated T5 checkpoint")
        env = dict(os.environ, STUDY_ROOT=str(parent), ARM="rrs_shared", STOP_AFTER=str(n),
                   CUDA_VISIBLE_DEVICES=run["devices"][gpu], RESUME_WORKER="1" if resume else "0",
                   TMPDIR=str(parent/"tmp"), TORCH_HOME=str(parent/"cache"), XDG_CACHE_HOME=str(parent/"cache"))
        key = f"{lane}_{n}"
        with (parent/f"output{n}.log").open("x") as output:
            process = subprocess.Popen([sys.executable,str(root/"entry.py")],cwd=parent,env=env,
                      stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        live[slot] = job, process, key
        records[key] = dict(lane=lane, arm=arm, seed=seed, stages=n, gpu=int(gpu), pid=process.pid,
                            status="running", started=time.time())

    def wave(jobs):
        pending = list(dict.fromkeys(jobs))
        keys = {f"{lane_name(arm,seed)}_{n}" for arm,seed,n in pending}
        while pending or live:
            check_limits()
            for slot, ((arm,seed,n), process, key) in list(live.items()):
                code = process.poll()
                if code is None:
                    continue
                receipt = reports(arm,seed)/("COMPLETE.json" if n == 10 else "PREFIX.json")
                valid = code == 0 and receipt.is_file() and read(receipt).get("status") == "completed"
                records[key].update(status="completed" if valid else "failed", exit_code=code, finished=time.time())
                del live[slot]
            if pending:
                memory = free()
                for i,gpu in enumerate(run["slots"]):
                    if i not in live and pending and memory[gpu] >= run["required_free_mib"]:
                        start(pending.pop(0),i)
                        memory[gpu] -= run["required_free_mib"]
            status("running")
            if pending or live:
                time.sleep(12)
        invalid = sorted(k for k in keys if records[k]["status"] != "completed")
        if invalid:
            raise RuntimeError("Unverified stage receipts for " + ", ".join(invalid))

    try:
        wave([("A0",0,1)])
        t1 = result("A0",0,1)
        if t1["stages"][0]["branch_readouts"] != refs["0"][0]["branch_readouts"]:
            raise ArithmeticError("The FedAvg shadow path differs from the archived T1 readouts")
        tail = [row["a_tail_med"] for rec in t1["ssb_diagnostics"] for row in rec["layers"]
                if row["a_tail_med"] is not None]
        if not tail:
            raise ValueError("No active singular directions in the FedAvg precheck")
        degenerate = median(tail) >= .95
        first = ("S2","S3","S1") if degenerate else ("S2","S3","S5","S4")
        gates["precheck"] = dict(tail_median=median(tail), active_layer_rounds=len(tail), degenerate=degenerate,
                                first_wave=first, archived_t1_equal=True)
        phase = "G-A"
        wave([(arm,0,5) for arm in first])
        screen = {arm: checked_compare(arm,0,5) for arm in first}
        top_contrast = {arm: screen[arm]["aia_pp"]-screen["S3"]["aia_pp"] for arm in ("S2","S5") if arm in screen}
        ranked = sorted((arm for arm in ("S2","S4","S5") if arm in screen),
                        key=lambda arm: (-screen[arm]["aia_pp"],arm))
        eligible = [arm for arm in ranked if passes_a(screen[arm]) and top_contrast.get(arm, .10) >= .10]
        selected = eligible[:2]
        gates["G-A"] = dict(screen=screen, vs_S3_pp=top_contrast, passed=eligible, selected=selected,
                            larger_fedavg_step_passed=passes_a(screen["S3"]))
        if selected:
            phase = "G-B"
            jobs = [(arm,seed,5) for arm in selected for seed in (1,2)]
            if any(arm in ("S2","S5") for arm in selected):
                jobs += [("S3",seed,5) for seed in (1,2)]
            if selected[0] == "S4":
                if "S1" not in first:
                    jobs.append(("S1",0,5))
                if len(ranked)>1 and ranked[1] not in selected:
                    jobs.append((ranked[1],1,5))
            wave(jobs)
            verify = {}
            for arm in selected:
                by_seed = [checked_compare(arm,seed,5) for seed in (0,1,2)]
                deltas = [v["aia_pp"] for v in by_seed]
                vs = None
                if arm in ("S2","S5"):
                    vs = mean(d - checked_compare("S3",seed,5)["aia_pp"] for seed,d in enumerate(deltas))
                verify[arm] = dict(by_seed=deltas, mean_aia_pp=mean(deltas), mean_vs_S3_pp=vs,
                                   passed=mean(deltas)>=.15 and min(deltas)>0 and (vs is None or vs>=.10))
            gates["G-B"] = verify
            finalists = [arm for arm in selected if verify[arm]["passed"]]
            if finalists:
                phase = "G-C"
                wave([(arm,seed,10) for arm in finalists for seed in (0,1,2)])
                final = {}
                for arm in finalists:
                    vals = [checked_compare(arm,seed,10) for seed in (0,1,2)]
                    a, t = mean(v["aia_pp"] for v in vals), mean(v["endpoint_pp"] for v in vals)
                    final[arm] = dict(mean_aia_pp=a, mean_endpoint_pp=t, passed=a>=0 and t>=0, by_seed=vals)
                gates["G-C"] = final
    except Exception as exc:
        for _,process,_ in live.values():
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
        status("failed", str(exc))
        raise
    finally:
        write(root,root/"decision.json",gates)
    phase = "done"
    status("completed")
