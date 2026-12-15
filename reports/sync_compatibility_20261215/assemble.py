"""Collect only completed, checked trajectories. No tensors or per-image data."""
import csv
from pathlib import Path
import sys

TABLES = {'verified': ('CHECKS',1), 'counts':('PER_STAGE',50),
          'old':('DRIFT',18), 'clients':('CLIENTS',90), 'fit':('FOLDS',594)}


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def write(file, rows):
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def assemble(source, out, preview=False):
    collected={k:[] for k in TABLES}
    for i in range(16):
        if preview and not (source/f'verified_{i}.csv').exists():
            continue
        for name,(_,expected) in TABLES.items():
            rows=read(source/f'{name}_{i}.csv')
            assert len(rows)==expected
            if name=='verified':
                checked=rows[0]
            assert all(all(r[k]==checked[k] for k in ('dataset','basis','seed','arm')) for r in rows)
            collected[name].extend(rows)
    assert len(collected['verified'])>0
    out.mkdir(parents=True,exist_ok=True)
    for name,(filename,_) in TABLES.items():
        write(out/(filename+'.csv'),collected[name])
    return collected


if __name__=='__main__':
    assemble(Path(sys.argv[1]),Path(__file__).resolve().parent)
