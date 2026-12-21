"""Serialize both trainings and both replay passes on a single device."""
import os
import subprocess
import time
from safety import guard,ROOT


def log(*args):
    print(time.strftime('%FT%TZ',time.gmtime()),*args,flush=True)


def main():
    for phase,program in enumerate(('step.py','post.py')):
        for i in (0,1):
            tag=f'{phase}.{i}'
            marker=ROOT/('done.'+tag)
            if marker.is_file():
                continue
            while True:
                guard()
                free=int(subprocess.check_output(['nvidia-smi','-i','7','--query-gpu=memory.free',
                                                  '--format=csv,noheader,nounits'],text=True))
                if free>=16000:
                    break
                time.sleep(90)
            with (ROOT/('log.'+tag)).open('a') as h:
                log('begin',tag,free,guard())
                with subprocess.Popen(['python','-B',program],env=dict(os.environ,INDEX=str(i)),
                                      stdout=h,stderr=subprocess.STDOUT) as p:
                    (ROOT/'child.pid').write_text(str(p.pid))
                    log('child',p.pid)
                    code=p.wait()
            if code:
                raise RuntimeError(('worker exit',tag,code))
            marker.write_text(str(time.time()))
            log('finished',tag,guard())
    log('complete',guard())


if __name__=='__main__':
    main()
