import os
import subprocess
import sys
from pathlib import Path

def pair(first):
    jobs=[]
    for i in range(first,first+2):
        gpu=6+i%2
        free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free<5500:
            raise RuntimeError(f'GPU {gpu} free memory {free} MiB')
        lane=Path(str(i)).resolve()
        lane.mkdir(exist_ok=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TMPDIR=str(lane))
        with (lane/'run.log').open('a') as log:
            p=subprocess.Popen([sys.executable,'../entry.py'],cwd=lane,env=env,stdout=log,stderr=subprocess.STDOUT)
        (lane/'pid').write_text(str(p.pid))
        jobs.append(p)
    codes=[p.wait() for p in jobs]
    if any(codes):
        raise RuntimeError(f'Pair {first} failed: {codes}')

if __name__=='__main__':
    for first in (0,2):
        pair(first)
    Path('complete').touch()
