"""Paired evaluation. The two classifiers are fixed before any test scoring."""
import json
import os
import time
from pathlib import Path
import torch

from heads import score, export
from measure import advance
from safety import guard


@torch.inference_mode()
def main():
    start = time.time()
    torch.set_num_threads(4)
    device = 'cuda' if os.environ['CUDA_VISIBLE_DEVICES'] else 'cpu'
    for seed in (0,1):
        root = Path(os.environ['CACHE'+str(seed)])
        receipt = json.loads((root/'V0.json').read_text())
        assert (receipt['mode'], receipt['seed'], receipt['tasks'], receipt['status']) == ('A0',seed,10,'completed')
        prev = means = None
        rows = []
        for task in range(1,11):
            guard()
            d = torch.load(root/f'cache{task:02}.pt', weights_only=True, mmap=True, map_location='cpu')
            assert d['task']==task
            prev,means = advance(d['packets'], d['older'] if task>1 else None, d['groups'][-1], prev, means, 20)
            rows.extend(score(*d['test'],means,prev,'ir',seed,'adamw',task,device))
            print('verified',seed,task,round(time.time()-start,2))
            del d
        export(Path(f'table_{seed}.csv'),rows)
    print('complete',guard(),time.time()-start)


if __name__=='__main__':
    main()
