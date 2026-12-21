"""Return only anonymous numeric rows. Never export logs, images, features or factors."""
import csv
import json
from pathlib import Path


def collect(root):
    assert all((root/f'done.{a}.{b}').exists() for a in range(2) for b in range(2))
    def read(path,n):
        with path.open() as f:
            result=list(csv.DictReader(f))
        assert len(result)==n, path.name
        return result
    result={k:[] for k in ('TRAINING','SOLVES','PROBES','CLIENTS','CHECKS','COUNTERS')}
    for i,track in enumerate(('D','M')):
        d=root/str(i)
        result['CHECKS']+=read(d/'check.csv',1)
        result['CLIENTS']+=read(d/'retention.csv',1350)
        for t in range(2,11):
            result['TRAINING']+=read(d/f'stage{t:02}.csv',1)
            cost=json.loads((d/f'cost{t:02}.json').read_text())
            usage=cost['communication']
            result['COUNTERS'].append(dict(track=track,stage=t,peak_bytes=int(cost['peak_bytes']),
                step_count=int(cost['steps']['n']),matrices=int(cost['steps']['matrices']),
                wire_cumulative=int(usage['RRS_compressed_upload']),
                formal_cumulative=sum(int(v) for v in usage.values())))
            for r in range(1,6):
                result['SOLVES']+=read(d/f'solve{t:02}_{r}.csv',2)
                result['PROBES']+=read(d/f'pred{t:02}_{r}.csv',10)
    return result


if __name__=='__main__':
    print(json.dumps(collect(Path.cwd()),allow_nan=False))
