"""Post hoc optimizer diagnostics. Does not alter selected candidates or gates."""
from statistics import mean
from summarize import source,by,single,POINTS,save


def main():
    rows = source('CERT')
    profile = []
    for layer in [*range(12),'all']:
        subset = rows if layer=='all' else by(rows,layer=layer)
        group = []
        for seed,t in POINTS:
            pt = by(subset,seed=seed,stage=t)
            for j in by(pt,arm='J'):
                k = single(pt,layer=j['layer'],arm='K')
                group.append((j,k))
        paired = [(float(j['client_drop']),float(k['client_drop'])) for j,k in group]
        summary = dict(layer=layer,comparisons=len(group),J_wins=sum(x>y for x,y in paired),
                       J_minus_K_drop=sum(x-y for x,y in paired))
        for pos,arm in enumerate(('J','K')):
            cur = [pair[pos] for pair in group]
            info = dict(steps=mean(int(x['iterations']) for x in cur),
                        capped=sum(int(x['iterations'])==16 for x in cur),
                        near_history=sum(float(x['history_ratio'])>=.9999 for x in cur),
                        history=mean(float(x['history_ratio']) for x in cur),
                        client_drop=sum(float(x['client_drop']) for x in cur),
                        shift=mean(float(x['displacement']) for x in cur))
            summary.update({arm+'_'+name:v for name,v in info.items()})
        profile.append(summary)
    save('PROFILE',profile)
    print('aggregated',profile[-1])
    basis = source('BASIS')
    n = sum(float(single(basis,seed=s,stage=t,arm='J')['client_drop'])>
            float(single(basis,seed=s,stage=t,arm='K')['client_drop']) for s,t in POINTS)
    print('points where J has lower objective',n)
    changes = by(source('CHANGES'),arm='J')
    delta = [int(x['won'])-int(x['lost']) for x in changes]
    print('J vs W by client',sum(x>0 for x in delta),sum(x==0 for x in delta),sum(x<0 for x in delta))


if __name__=='__main__':
    main()
