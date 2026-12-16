"""Exploratory decomposition only. Does not change a training or screening decision."""
from summarize import HERE, ARMS, POINTS, read, write, select, total, avg


def layer_summary():
    block = read(HERE/'SHADOW_BLOCK.csv')
    out = []
    def summarize(z,a):
        return total(select(z,arm=a),'val_loss')
    e,w = summarize(block,'E'),summarize(block,'W')
    energy = total(select(block,arm='E'),'val_proposal_energy')
    groups = [(str(i),[i]) for i in range(12)]
    groups += [('0-3',range(4)),('4-7',range(4,8)),('8-11',range(8,12)),('all',range(12))]
    for layer,layers in groups:
        for suffix in ['Q','V','QV']:
            part = [r for r in block if int(r['layer']) in layers and r['block'] in suffix]
            raw = {a:summarize(part,a) for a in ARMS}
            out.append(dict(layer=layer,projection=suffix,
                       energy_pct=100*total(select(part,arm='E'),'val_proposal_energy')/energy,
                       baseline_loss_pct=100*raw['E']/e,
                       recovered_share_pct=100*(raw['E']-raw['W'])/(e-w),
                       **{a+'_val_loss':raw[a] for a in ARMS},
                       **{a+'_reduction_pct':100*(1-raw[a]/raw['E']) for a in ARMS[1:]}))
    assert abs(sum(r['recovered_share_pct'] for r in out if r['layer'].isdigit() and r['projection']=='QV')-100)<1.e-8
    write('LAYERS',out)


def changes():
    sh = read(HERE/'SHADOW_CLIENT.csv')
    v = read(HERE/'CLIENTS.csv')
    out = []
    for s,t in POINTS:
        for slot in range(10):
            ix = dict(seed=s,stage=t,slot=slot)
            e, = select(sh,**ix,arm='E')
            w, = select(sh,**ix,arm='W')
            r, = select(v,**ix,arm='E')
            q, = select(v,**ix,arm='W')
            assert e['val']==r['n']==q['n']
            out.append(dict(**ix,n=int(r['n']),
                reduction_pct=100*(1-float(w['val_loss'])/float(e['val_loss'])),
                val_net=int(q['hits'])-int(r['hits']),
                within_net=int(q['within'])-int(r['within']),
                stolen_net=int(q['stolen'])-int(r['stolen'])))
    assert all(r['val_net']==r['within_net']-r['stolen_net'] for r in out)
    write('DIRECTION',out)
    print('Client comparison W vs E',
          dict(positive=sum(r['val_net']>0 for r in out),ties=sum(r['val_net']==0 for r in out),
               negative=sum(r['val_net']<0 for r in out),avg_macro_pp=avg(100*r['val_net']/r['n'] for r in out)))


if __name__=='__main__':
    layer_summary()
    if (HERE/'PER_STAGE.csv').exists():
        changes()
