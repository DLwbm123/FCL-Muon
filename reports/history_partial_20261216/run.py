"""Independent forks on the original archived trajectory. Keep all training local to each fork."""
import copy
import gc
import os
import time

import torch
import engine
import worker
from engine import (load, factor, reset, split, train, read, dump, log, check_ref,
                    advance_archive, verify_end)
from fcl.checkpoint import atomic_save, rng_state
from limits import ROOT, guard
from controlled import ARMS, Step, setup_space, measurements
from validate import numerical_check

SEEDS = (0, 2)
STAGES = (3, 6, 8)


def recover(seed, t, mode):
    tag = f"{seed}_{t}_{mode}"
    path = ROOT/f"point_{tag}.pt"
    if not path.exists():
        return None
    snap = torch.load(path, weights_only=True, map_location="cpu")
    assert (snap["seed"], snap["stage"], snap["mode"]) == (seed, t, mode)
    assert snap["B"].shape == (24, 768, 32) and snap["A"].shape == (12, 32, 768)
    assert len(read(ROOT/f"steps_{tag}.csv")) == 240
    return snap


def fork(p, seed, t, s, v, mode):
    p.logs, p.mode = [], mode
    reset(seed, t)
    head = p.model.rows[-1].detach().cpu().clone()
    basis = torch.stack([a.A for a in p.model.adapters.values()]).cpu()
    records, count, end = train(p, s, head, rng_state())
    snap = dict(seed=seed, stage=t, mode=mode, head=head, A=basis,
                B=torch.stack(list(p.model.b_parameters())).detach().cpu(),
                cpu=end["torch"], cuda=end["cuda"][0], sizes=torch.tensor(list(map(len, s))))
    assert torch.isfinite(snap["B"]).all()
    if mode != "E":
        ref = recover(seed, t, "E")
        for k in ("head", "A", "cpu", "cuda", "sizes"):
            assert torch.equal(snap[k], ref[k]), (seed, t, mode, k)
    tag = f"{seed}_{t}_{mode}"
    rows = [dict(seed=seed, stage=t, arm=mode, support=len(s[x["slot"]]), val=len(v[x["slot"]]), **x)
            for x in measurements(p, records)]
    dump(ROOT/f"steps_{tag}.csv", rows)
    guard()
    atomic_save(snap, ROOT/f"point_{tag}.pt")
    log("complete branch", tag, count, torch.cuda.max_memory_allocated(), guard())


def point(p, seed, t, state, mu):
    from evaluate import evaluate
    s, v = split(p, t)
    assert p.s["history"].committed == set(range(t-1))
    rows = setup_space(p, seed, t)
    dump(ROOT/f"space_{seed}_{t}.csv", rows)
    anchor = p.model
    for mode in ARMS:
        guard()
        if recover(seed, t, mode) is not None:
            log("existing", seed, t, mode)
            continue
        p.s.update(round=0, phase="round_start")
        log("training", seed, t, mode)
        p.model = copy.deepcopy(anchor)
        try:
            fork(p, seed, t, s, v, mode)
        finally:
            p.model = anchor
    evaluate(p, seed, t, s, v, state, mu, recover)
    p.logs = []
    p.geom = p.hist = None


def run(seed):
    from evaluate import enable_lossless_cache
    done = ROOT/f"end_{seed}.csv"
    if done.exists():
        assert len(read(done)) == 1
        return
    p, state, mu = load(seed)
    enable_lossless_cache(p)
    bases = []
    for t in range(2, 11):
        guard()
        start = time.monotonic()
        p.keep, p.tokens, p.packets = False, [], {}
        p.s.update(task=t-1, round=0, phase="task_start", stat_branches={"full": state},
                   unified_stats=state)
        reset(seed, t)
        p.initialize_task()
        payload = torch.load(factor(seed, t), map_location="cpu", weights_only=True)
        assert payload["task"] == t and len(payload["layers"]) == 12
        bases.append(dict(seed=seed, stage=t, **check_ref(p, payload)))
        if t in STAGES:
            point(p, seed, t, state, mu)
        state, mu = advance_archive(p, t, payload, state, mu)
        log("restored", seed, t, round(time.monotonic()-start, 1), guard())
    check = verify_end(p, state, mu, seed)
    expected = len(ARMS)*sum(len(p.ids("test", j)) for t in STAGES for j in range(t))
    assert p.accesses["test_loaded"] <= expected
    dump(ROOT/f"restore_{seed}.csv", bases)
    dump(done, [dict(**check, expected_if_uninterrupted=expected)])
    log("closed", seed, check, guard())


if __name__ == "__main__":
    assert __debug__ and torch.cuda.device_count() == 1
    uuid = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    assert uuid == os.environ["CUDA_VISIBLE_DEVICES"][4:].lower()
    worker.setup()
    log("algebra", numerical_check("cuda"))
    engine.STAGES = STAGES
    engine.InputStep = Step
    for seed in SEEDS:
        key = ("ir", "rrs", seed, "equal")
        worker.check_source(key, worker.selected(key))
        run(seed)
        gc.collect()
        torch.cuda.empty_cache()
    log("finished", guard())
