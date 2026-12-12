"""Aggregate the already recorded confusion matrices by time of class arrival."""
import json
import csv
import os
from pathlib import Path


def by_task(root,arm):
    stages=json.loads((root/'metrics.json').read_text())['stages']
    assert len(stages)==10
    for t,stage in enumerate(stages,1):
        for branch in ('identity','translation','mean_only','full'):
            data=stage['branch_readouts'][branch]
            cm=data['confusion']
            assert len(cm)==20*t
            for j in range(t):
                group=range(j*20,(j+1)*20)
                num=sum(cm[c][c] for c in group)
                total=sum(sum(cm[c]) for c in group)
                assert abs(num/total-data['per_task'][j])<1e-10
                yield dict(arm=arm,seed=0,stage=t,arrival=j+1,branch=branch,
                           samples=total,hits=num,all_seen_pct=100*num/total)


if __name__=='__main__':
    z=list(by_task(Path(os.environ['PATH2']),'equal'))+list(by_task(Path('10'),'shared'))
    assert len(z)==440
    with Path('ARCHIVE_BY_TASK.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(z[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(z)
    print('verified',len(z))
