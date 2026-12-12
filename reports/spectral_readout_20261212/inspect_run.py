"""Read A0 cached training tensors using memory maps. Never index evaluator data."""
import csv
import json
import os
import time
from pathlib import Path
import torch

from measure import proxy, advance
from safety import guard


@torch.inference_mode()
def main():
    start = time.time()
    torch.set_num_threads(4)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    rows = []
    for seed in (0,1):
        root = Path(os.environ['CACHE'+str(seed)])
        receipt = json.loads((root/'V0.json').read_text())
        assert (receipt['mode'], receipt['seed'], receipt['tasks'], receipt['status']) == ('A0',seed,10,'completed')
        prev = old = None
        for task in range(1,11):
            guard()
            d = torch.load(root/f'cache{task:02}.pt', weights_only=True, mmap=True, map_location='cpu')
            assert d['task']==task
            if task > 1:
                rows.extend(proxy(d['older'], prev, old, seed, task))
            if task < 10:
                prev,old = advance(d['packets'], d['older'] if task>1 else None,
                                   d['groups'][-1], prev, old, 20)
            print('done',seed,task,round(time.time()-start,2))
            del d
    assert len(rows)==108
    with open('PROXY.csv.tmp','w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    os.replace('PROXY.csv.tmp','PROXY.csv')
    print('complete',guard(),time.time()-start)


if __name__=='__main__':
    main()
