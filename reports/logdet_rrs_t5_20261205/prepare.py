"""Register two T5 continuations against the read-only original RRS archive."""

from hashlib import sha256
import json
import os
from pathlib import Path
import time


def put(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    anchor = Path(os.environ['ANCHOR_ROOT'])
    root = Path.cwd()
    frozen = json.loads((anchor/'src/reports/FROZEN_PROTOCOL.json').read_text())
    config = frozen['config']
    keys = ('dataset', 'seed', 'alpha', 'rank', 'rounds', 'epochs', 'batch')
    if tuple(config[key] for key in keys) != ('seq-imagenetr', 0, .05, 32, 5, 5, 16):
        raise ValueError('Wrong original experiment')
    if not frozen['task_end_statistics'] or frozen['rrs_branch_modes'] != ['identity', 'translation', 'mean_only', 'full']:
        raise ValueError('Wrong original statistics protocol')
    for stage in range(1, 6):
        ref = json.loads((anchor/f'src/reports/rrs_shared/T{stage}.json').read_text())
        if ref['task'] != stage or ref['status'] != 'evaluated_and_reload_verified':
            raise ValueError('Baseline stage not qualified')

    source = list((root/'src').rglob('*.py')) + [root/name for name in ('entry.py', 'probe.py', 'logdet_probe.py', 'protocol.md')]
    hashes = {str(path):sha256(path.read_bytes()).hexdigest() for path in source}
    start = time.time()
    clock = dict(started=start, deadline=start+5*3600)
    for slot, mode, gpu in (('01','pooled', '5'), ('02','logdet', '6')):
        lane = root/slot
        p = lane/'src'
        for name in ('manifests', 'reports', 'runs'):
            (p/name).mkdir(parents=True)
        for name in ('tmp', 'cache'):
            (lane/name).mkdir()
        (p/'data').symlink_to((anchor/'src/data').resolve(strict=True), target_is_directory=True)
        manifest = frozen['manifest_name']
        (p/'manifests'/manifest).symlink_to((anchor/'src/manifests'/manifest).resolve(strict=True))
        (lane/'entry.py').symlink_to(root/'entry.py')
        options = {**config, 'spectral_variant':mode}
        put(p/'reports/FROZEN_PROTOCOL.json', dict(frozen, **clock, config=options, source_sha256=hashes,
             code_identity=os.environ['SOURCE_REVISION']))
        put(lane/'job.json', dict(variant=mode, gpu=gpu, tasks=5))
    put(root/'launch.json', dict(**clock, baseline='archived A0 T1–T5', start_from=1,
                               pids_pending=True, revision=os.environ['SOURCE_REVISION']))


if __name__ == '__main__':
    main()
