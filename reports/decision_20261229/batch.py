"""Independent budget supervisor. The timeout process is the group leader."""
import fcntl
import json
import os
import signal
import subprocess as sp
import time
from limits import ROOT, guard

lock=(ROOT/'queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
clock=json.loads((ROOT/'clock.json').read_text())
left=int(clock['deadline']-time.time()-90)
assert left>=180 and not (ROOT/'complete.json').exists()
print('preflight',guard(),left,flush=True)
child=sp.Popen(['timeout','-k','25',str(left),'python','-B','driver.py'],
               start_new_session=True,pass_fds=(lock.fileno(),))
(ROOT/'child.pid').write_text(str(child.pid))
try:
    while child.poll() is None:
        guard()
        try:
            child.wait(timeout=15)
        except sp.TimeoutExpired:
            pass
except BaseException:
    if child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:
            child.wait(timeout=20)
        except sp.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL)
    raise
finally:
    print('exit',child.poll(),time.time(),flush=True)
raise SystemExit(child.returncode)
