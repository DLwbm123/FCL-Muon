"""Paired event-driven queue. Run under one external process-group timeout."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

def launch(seed, pca):
    base = Path.cwd()
    processes = []
    for variant in (0,1):
        lane = base / str(2 * ({2:1,0:2,1:3}[seed] if pca else 0) + variant)
        lane.mkdir(exist_ok=True)
        env = dict(os.environ, STUDY_ROOT=os.environ[f'REF{seed}'],
                   CUDA_VISIBLE_DEVICES=str(6+variant), RUN_SEED=str(seed),
                   WRITE_VARIANT=str(variant), BASIS_VARIANT=str(int(pca)), TMPDIR=str(lane))
        env['TORCH_HOME'] = str(Path(env['STUDY_ROOT'])/'cache')
        free = int(subprocess.check_output(['nvidia-smi','-i',str(6+variant),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free < 5500:
            raise RuntimeError('Insufficient free memory before launch')
        with (lane/'run.log').open('a') as log:
            proc = subprocess.Popen([sys.executable,'../entry.py'], cwd=lane,env=env,stdout=log,stderr=subprocess.STDOUT)
        (lane/'pid').write_text(str(proc.pid))
        processes.append((proc,lane))
    codes = [proc.wait() for proc,lane in processes]
    if any(codes):
        raise RuntimeError(f'paired runs exited with {codes}')
    arms = [[json.loads((lane/f'stage{t:02}.json').read_text()) for t in range(1,11)] for _,lane in processes]
    assert arms[0][0]['counts'] == arms[1][0]['counts']
    for a,b in zip(*arms):
        for k in ('samples','old_n','new_n'):
            assert a['counts'][k] == b['counts'][k]
        assert a['communication'] == b['communication'] and a['local_steps'] == b['local_steps']
    means = [sum(r['counts']['hits']/r['counts']['samples'] for r in arm[1:])/9 for arm in arms]
    return 100*(means[1]-means[0])

if __name__ == '__main__':
    delta = launch(2,False)
    Path('gate.json').write_text(json.dumps(dict(delta_pp=delta,advance=delta>0)))
    if delta > 0:
        for seed in (2,0,1):
            print(seed, launch(seed,True), flush=True)
    Path('complete').touch()
