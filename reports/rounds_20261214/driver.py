"""Serial workers under one external timeout. Process arguments contain no dataset paths."""
import json
import os
from pathlib import Path
import subprocess
import time

from safety import ROOT,guard


def log(*x):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*x,flush=True)


def main():
    deadline=json.loads((ROOT/'clock.json').read_text())['deadline']
    mode=int(os.environ.get('PHASE','0'))
    assert mode in (0,1)
    worker=['worker.py','review.py'][mode]
    for seed in (0,1,2):
        stamp=ROOT/f'done.{mode}.{seed}'
        if stamp.is_file():
            continue
        guard()
        while True:
            free=int(subprocess.check_output(['nvidia-smi','-i','7','--query-gpu=memory.free',
                                             '--format=csv,noheader,nounits'],text=True))
            if free>=13000:
                break
            guard()
            log('memory wait',seed,free)
            time.sleep(180)
        if deadline-time.time()<(2700 if mode==0 else 900):
            raise TimeoutError('insufficient startup margin')
        env=dict(os.environ,RUN_SEED=str(seed))
        log('worker',mode,seed,'free MiB',free,'allocated',guard())
        with (ROOT/f'log.{mode}.{seed}').open('a') as h:
            with subprocess.Popen(['python',worker],cwd=ROOT,env=env,stdout=h,stderr=subprocess.STDOUT) as proc:
                (ROOT/'child.pid').write_text(str(proc.pid))
                code=proc.wait()
        if code:
            raise RuntimeError(('worker exit',mode,seed,code))
        stamp.write_text(str(time.time()))
        log('finished',mode,seed,guard())
    log('all complete',mode,guard())


if __name__=='__main__':
    main()
