"""Collect only specific aggregate shards. Recheck controls, budgets and test counts."""
import math
import sys
from pathlib import Path
from report import read, write, index, POINTS, GROUPS, key, armkey, label, analyze


def controls(tables,parent,points=POINTS):
    before=index(read(parent/'gain_match_20261213'/'CLIENTS.csv'),
                 lambda a:(armkey(a),a['slot']))
    low=index([a for a in read(parent/'norm_match_20261213'/'CLIENTS.csv')
               if a['arm']=='W_low'],lambda a:(key(a),a['slot']))
    for r in tables['clients']:
        a,k=r['arm'],r['slot']
        if a in ('start','F','W'):
            old=before[(key(r),r['head'],'F1' if a=='F' else a),k]
            groups=GROUPS
        elif a=='M' and r['head']=='frozen':
            old=low[key(r),k]
            groups=('v','old','new')
        else:
            continue
        for g in groups:
            for n in ('n','hits','within','cross','stolen','start_lost','start_gained',
                      'kept','fed_lost','fed_gained'):
                col=g+'_'+n
                assert old[col]==r[col],(armkey(r),k,col)
            assert abs(old[g+'_loss']-r[g+'_loss'])<=1.e-7
    actual=index(tables['check'],lambda a:(key(a),a['arm']))
    source=index(read(parent/'mgsa_20261213'/'CHECK.csv'),lambda r:(key(r),r['arm']))
    for p in points:
        for a in ('F','W'):
            now,r=actual[p,a],source[p,a]
            for k in ('norm_BA','ec','eh','loss'):
                assert math.isclose(now[k],r['regression_loss' if k=='loss' else k],
                                    rel_tol=1.e-6,abs_tol=1.e-10)


def unpack(raw,out):
    src=Path(__file__).resolve().parent.parent
    names=('check','lock','blocks','modes','clients','flows','cohorts')
    tables={name:[] for name in (*names,'end')}
    for p in POINTS:
        for name in names:
            part=read(raw/f'{name}_{label(p)}.csv')
            assert part and all(key(r)==p for r in part)
            tables[name].extend(part)
    for seed in (0,1):
        row,=read(raw/f'end_{seed}.csv')
        assert row['seed']==seed and row['train_steps']==0 and row['test_loaded']==10377
        assert max(row[k] for k in ('qkv_max_abs','history_rel','center_max_abs','scatter_rel'))<=1.e-5
        tables['end'].append(row)
    controls(tables,src)
    for name,rows in tables.items():
        write(out/(name.upper()+'.csv'),rows)
    analyze(out,out)


if __name__=='__main__':
    unpack(Path(sys.argv[1]),Path(sys.argv[2]))
