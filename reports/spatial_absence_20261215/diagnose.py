"""Descriptive post hoc opportunity within the five frozen arms. No new selection."""
import csv
from pathlib import Path
from statistics import mean


def read(root, name):
    with (root/name).open() as handle:
        return list(csv.DictReader(handle))


def diagnose(root):
    observed=read(root,'OBSERVED.csv')
    decisions=read(root,'BY_POINT.csv')
    arms=('F','L','H','E','O')
    rows=[]
    for d in decisions:
        loc=d['seed'],d['stage']
        table={r['arm']:r for r in observed if (r['seed'],r['stage'])==loc}
        assert tuple(table)==arms
        base=table['F']
        pick=table[d['choice']]
        result=dict(seed=loc[0],stage=loc[1],choice=d['choice'])
        for group in ('old','new','all'):
            col=group+'_hits' if group!='all' else 'hits'
            n=group+'_n' if group!='all' else 'samples'
            assert len({int(x[n]) for x in table.values()})==1
            delta={k:int(x[col])-int(base[col]) for k,x in table.items()}
            count=int(base[n])
            actual=delta[d['choice']]
            margin=max(delta.values())
            assert abs(float(d[group+'_pp'])-100*actual/count)<1e-10
            result.update({group+'_n':count,group+'_F_hits':int(base[col]),group+'_picked_hits':int(pick[col]),
                           group+'_net':actual,group+'_best_net':margin,group+'_best_pp':100*margin/count})
            if group!='all':
                assert actual==int(pick[group+'_gain'])-int(pick[group+'_loss'])
                result[group+'_gain']=int(pick[group+'_gain'])
                result[group+'_loss']=int(pick[group+'_loss'])
            if group=='old':
                for arm,value in delta.items():
                    result['old_net_'+arm]=value
        rows.append(result)
    assert len(rows)==4
    with (root/'COUNTS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for group in ('old','new','all'):
        print(group,'net',sum(r[group+'_net'] for r in rows),
              'chosen pp',mean(float(d[group+'_pp']) for d in decisions),
              'best pp in hindsight',mean(r[group+'_best_pp'] for r in rows))


if __name__=='__main__':
    diagnose(Path(__file__).resolve().parent)
