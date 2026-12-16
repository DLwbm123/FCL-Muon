"""Replay the six archived trajectories on the assigned device. No optimizer or backward pass."""
import csv
import os
import time

import torch
from torch.nn.functional import linear
import worker as prior
from limits import ROOT, guard
from sweep import scan


COUNT_FIELDS = ("samples", "hits", "old_n", "new_n", "old_hits", "new_hits",
                "old_within_hits", "new_within_hits", "old_to_new", "new_to_old",
                "old_gain", "old_loss", "new_gain", "new_loss")


def export(name, rows):
    target = ROOT / name
    tmp = target.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(target)


def anchors():
    with (ROOT / "anchors.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == "ir" and r["basis"] == "rrs"
                and r["arm"] in ("adamw", "equal") and r["cell"] in ("actual", "center")]
    ref = {(int(r["seed"]), r["arm"], int(r["stage"]), r["cell"]): r for r in rows}
    assert len(ref) == len(rows) == 120
    return ref


def measure(scores, y, cut, ref, baseline):
    counts = prior.count(scores, y, cut, baseline)
    prior.compare(counts, ref, COUNT_FIELDS, (ref["arm"], ref["seed"], ref["stage"], ref["cell"]))
    vo, io = scores[:, :cut].max(1)
    vn, jn = scores[:, cut:].max(1)
    jn += cut
    gap = vo.double() - vn.double()
    assert torch.equal(torch.where(gap < 0, jn, io), scores.argmax(1))
    old_ok, new_ok = io == y, jn == y
    info, spans = scan(gap.tolist(), old_ok.tolist(), new_ok.tolist())
    assert (info["zero_old"], info["zero_new"]) == (counts["old_hits"], counts["new_hits"])
    assert (info["old_ceiling"], info["new_ceiling"]) == (counts["old_within_hits"], counts["new_within_hits"])
    # Verify the actual per-example prediction rule at the reported zero-loss point.
    kept = torch.where(gap < info["delta"], jn, io) == y
    assert torch.equal(kept[y < cut], (scores.argmax(1) == y)[y < cut])
    assert int(kept[y >= cut].sum()) == info["protected_new"]
    return dict(old_n=counts["old_n"], new_n=counts["new_n"], **info), spans


@torch.no_grad()
def replay(i, key, ref):
    _, _, seed, arm = key
    ctrl = prior.selected(key)
    p, cpt, state, first = prior.restore(key, ctrl)
    for cell in ("actual", "center"):
        prior.compare(first, ref[seed, arm, 1, cell], prior.FIELDS, (key, 1, cell))
    mu = state["means"]
    cached = prior.paths(key, 2).name.startswith("cache")
    loaded = 0
    rows, frontier = [], []
    for t in range(2, 11):
        guard()
        start = time.time()
        path = prior.paths(key, t)
        if cached:
            buf = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            assert buf["task"] == t
            pre, post = buf["older"], buf["groups"][-1]
        else:
            pre = prior.train_features(p, t)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            assert payload["task"] == t and len(payload["layers"]) == 12
            prior.install_factors(p.model, payload, t)
            post = prior.train_features(p, t)
        for (x, y), ids in zip(pre, p.manifest["partitions"]["train"][t-1], strict=True):
            assert len(ids) == len(x)
            assert torch.equal(y, torch.tensor([p.manifest["labels"]["train"][u] for u in ids]))
        packets = prior.packed(p, pre, post, t)
        nxt, centers, _ = prior.actual(packets, pre, post, state, mu, cpt)
        assert int(nxt["counts"].sum()) == sum(len(p.ids("train", j)) for j in range(t))
        groups = buf["groups"] if cached else [prior.train_features(p, j) for j in range(1, t)]+[post]
        _, truth, _ = prior.oracle(p, groups)
        assert torch.equal(truth["counts"], nxt["counts"])
        assert torch.equal(centers[-cpt:], truth["means"][-cpt:])
        z, y = buf["test"] if cached else prior.test_features(p, t)
        assert len(z) == len(y) == len(p.ids("test", t-1)) + int(ctrl[t]["old_n"])
        test_x = z.float().cuda()
        for cell, means in (("actual", centers), ("center", truth["means"])):
            _, w, b = prior.lda(means, nxt["scatter"], nxt["counts"].sum())
            scores = linear(test_x, w.float().cuda(), b.float().cuda()).cpu()
            assert scores.shape == (len(y), cpt*t) and bool(scores.isfinite().all())
            if cell == "actual":
                baseline = scores.argmax(1) == y
                new_scores = scores[:, -cpt:]
            else:
                assert torch.equal(scores[:, -cpt:], new_scores)
            data, spans = measure(scores, y, (t-1)*cpt, ref[seed, arm, t, cell], baseline)
            meta = dict(seed=seed, stage=t, arm=arm, cell=cell)
            rows.append(dict(**meta, **data))
            frontier.extend(dict(**meta, old_first=a, old_last=b, best_new=n) for a,b,n in spans)
        state, mu = nxt, centers
        if not cached:
            loaded += int(nxt["counts"].sum())+len(p.ids("train", t-1))
            for adapter in p.model.adapters.values():
                adapter.merge()
        del groups, z, y, pre, post, packets, truth, test_x
        if cached:
            del buf
        export(f"points_{i}.csv", rows)
        export(f"curve_{i}.csv", frontier)
        print("stage", i, t, round(time.time()-start, 2), guard(), int(time.time()))
    test_loaded = 0 if cached else sum(int(ctrl[t]["samples"]) for t in range(2, 11))
    assert p.accesses == dict(train_loaded=loaded, test_loaded=test_loaded), p.accesses
    terminal = ""
    if not cached:
        final = torch.load(prior.paths(key, 10).with_name("latest.pt"), map_location="cpu",
                           weights_only=False, mmap=True)
        assert final["state"]["merges"] == list(range(10))
        terminal = max(float((a.base.weight.cpu()-final["model"][f"backbone.blocks.{j}.attn.qkv.base.weight"]).abs().max())
                       for j, a in p.model.adapters.items())
        assert terminal == 0.
    assert len(rows) == 18
    export(f"check_{i}.csv", [dict(seed=seed, arm=arm, source="cache" if cached else "factors",
                                  stages=10, cells=len(rows), terminal_abs=terminal,
                                  peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 1),
                                  **p.accesses)])
    print("done", i, guard(), int(time.time()))


if __name__ == "__main__":
    assert __debug__ and torch.cuda.device_count() == 1
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    assert uuid.startswith("GPU-") and str(torch.cuda.get_device_properties(0).uuid).lower().replace("gpu-", "") == uuid[4:].lower()
    prior.setup()
    refs = anchors()
    plan = [("ir", "rrs", s, a) for s in range(3) for a in ("adamw", "equal")]
    for key in plan:
        prior.check_source(key, prior.selected(key))
    prior.Indexed.__getitem__ = prior.lookup
    print("verified", len(plan), int(time.time()))
    for i, key in enumerate(plan):
        if not (ROOT / f"check_{i}.csv").exists():
            print("begin", i, guard(), int(time.time()))
            torch.cuda.reset_peak_memory_stats()
            replay(i, key, refs)
            torch.cuda.empty_cache()
    print("complete", guard(), int(time.time()))
