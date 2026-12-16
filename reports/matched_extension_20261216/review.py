"""Post-training audit. Launch from a fresh subdirectory of the original queue."""
import csv
import json
import os
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, os.environ["SYNC_ROOT"])
import worker as replay
from limits import ROOT, guard


def path(key, stage):
    dataset, basis, seed, arm = key
    assert (dataset, basis) == ("ir", "rrs") and seed in (0, 1)
    pos = 2 * seed + ("half", "three_quarters").index(arm)
    return ROOT.parent / str(pos) / f"factors_{stage:02}.pt"


def main():
    assert ROOT.parent.joinpath("clock.json").read_bytes() == (ROOT / "clock.json").read_bytes()
    assert __debug__ and torch.cuda.device_count() == 1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().replace("gpu-", "") == os.environ["CUDA_VISIBLE_DEVICES"][4:].lower()
    replay.setup()
    replay.paths = path
    replay.Indexed.__getitem__ = replay.lookup
    plan = [("ir", "rrs", s, a) for s in (0, 1) for a in ("half", "three_quarters")]
    anchors = []
    for i, key in enumerate(plan):
        assert (ROOT.parent / f"done.{i}").exists()
        for t in range(1, 11):
            record = json.loads(path(key, t).with_name(f"stage{t:02}.json").read_text())
            assert (record["seed"], record["arm"], record["stage"]) == (*key[2:], t)
            anchors.append(dict(dataset=key[0], basis=key[1], seed=key[2], arm=key[3], stage=t,
                                **{k: record[k] for k in replay.FIELDS}, joint_hits=""))
    with (ROOT / "control.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=anchors[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(anchors)
    for key in plan:
        replay.check_source(key, replay.selected(key))
    for i, key in enumerate(plan):
        if (ROOT / f"verified_{i}.csv").exists():
            continue
        print("begin", i, guard(), int(time.time()))
        replay.replay(i, key)
        torch.cuda.empty_cache()
    print("complete", guard(), int(time.time()))


if __name__ == "__main__":
    main()
