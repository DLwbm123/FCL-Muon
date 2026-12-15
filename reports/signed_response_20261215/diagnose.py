"""Descriptive after-the-fact audit. Neither input to forecasts nor a seventh arm."""
import itertools
from statistics import mean,median
from summarize import read,write,key,per_point,METHODS


def check(data):
    out=[]
    for (seed,t),group in itertools.groupby(data,key=lambda x:key(x)[:2]):
        rows=list(group)
        assert len(rows)==12
        # For interpretation only. These quantities require true test responses.
        given=[dict(z,D=z['mismatch']) for z in rows]
        agreement=per_point(given,'loss','all')
        gap=per_point(given,'gap_loss','all')
        # The ordinal relation of D and G, and of D and the pairing control.
        dg=per_point(rows,'G','all')
        dp=per_point(rows,'P','all')
        between=[abs(int(a['loss'])-int(b['loss'])) for a,b in itertools.combinations(rows,2)]
        both=[abs(int(a['loss'])-int(b['loss'])) for a,b in itertools.combinations(rows,2)
              if a['loss']!=b['loss']]
        out.append(dict(seed=seed,stage=t,n=rows[0]['n'],
                   actual_stat_vs_net=agreement['D'],actual_stat_vs_margin=gap['D'],
                   D_vs_G=dg['D'],D_vs_P=dp['D'],usable=len(both),
                   one_image=between.count(1),median_abs_hits=median(both) if both else '',
                   min_net=min(int(z['loss']) for z in rows),max_net=max(int(z['loss']) for z in rows),
                   mean_lost=mean(int(z['lost']) for z in rows),
                   mean_gained=mean(int(z['gained']) for z in rows)))
    return out


if __name__=='__main__':
    write('DIAGNOSIS.csv',check(read('CANDIDATES.csv')))
