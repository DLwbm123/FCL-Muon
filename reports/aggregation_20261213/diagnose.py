"""Descriptive check of the response surrogate, using the released rows.

The optional --figure switch needs Matplotlib. No predictions or thresholds
from this analysis enter candidate generation or the predeclared screens.
"""
import argparse
from pathlib import Path
from summarize import read, write, typed, CANDIDATES, ROOT, POINTS, EPS


def group(rows,arm,anchors):
    return [r for r in rows if r['arm']==arm and (r['seed'],r['stage']) in anchors]


def sign(x):
    return int(x>EPS)-int(x < -EPS)


def detail(rows,arm,seed,stage):
    def count(a,b):
        return sum(sign(r['gain_val'])==a and sign(r['vs_fed'])==b for r in rows)
    return dict(arm=arm,seed=seed,stage=stage,positions=len(rows),
                **{x+'_'+y:count(i,j)
                   for i,x in ((1,'better_response'),(0,'tied_response'),(-1,'worse_response'))
                   for j,y in ((1,'better_R'),(0,'tied_R'),(-1,'worse_R'))},
                correct_recovered=sum(r['fed_rescued'] for r in rows),
                correct_lost=sum(r['fed_new_loss'] for r in rows))


def plot(data,output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    colors={2:'#4a62ac',5:'#13796c',10:'#b5631c'}
    names={'regression':'Weighted regression','mean':'Mean under constraints',
           'joint':'Maximin under constraints','shuffled':'Shuffled client moments'}
    fig,axs=plt.subplots(2,2,figsize=(11.2,8.2),sharex=True,sharey=True)
    fig.subplots_adjust(left=.107,bottom=.142,right=.965,top=.826,hspace=.37,wspace=.095)
    fig.text(.066,.947,'Client response and new-vs-old discrimination',fontsize=18,weight='bold',color='#152d43')
    fig.text(.066,.905,'Each point pairs one client with its own FedAvg result. Improvements lie to the right and above zero.',
             fontsize=11,color='#405569')
    handles=([Line2D([0],[0],marker='s',color=col,ls='',label=f'T{t}') for t,col in colors.items()]+
             [Line2D([0],[0],marker=s,color='#456078',ls='',label=f'Seed {i}',markersize=7)
              for i,s in enumerate(('o','^'))])
    fig.legend(handles=handles,ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.51,.08),
               handletextpad=.2,columnspacing=1.6)
    rows=[r for r in data if r['arm'] in names]
    def limits(key):
        a=min([0]+[r[key] for r in rows])
        b=max([0]+[r[key] for r in rows])
        pad=max((b-a)*.07,1e-6)
        return a-pad,b+pad
    for ax,(arm,text) in zip(axs.flat,names.items(),strict=True):
        d=group(rows,arm,POINTS)
        counts=detail(d,arm,'all','all')
        both=counts['better_response_better_R']
        conflict=counts['better_response_worse_R']
        ax.set_title(text,fontsize=13,loc='left',pad=21,color='#172f47',weight='bold')
        ax.text(0.,1.025,f'Both better  {both}     Better response, worse loss  {conflict}',
                transform=ax.transAxes,fontsize=9.5,color='#435970')
        ax.set_xlim(*limits('gain_val'))
        ax.set_ylim(*limits('vs_fed'))
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_axisbelow(True)
        ax.grid(True,color='#e5ebef',linewidth=.8)
        ax.axhline(0,color='#708294',linewidth=.95)
        ax.axvline(0,color='#708294',linewidth=.95)
        for seed,stage in POINTS:
            pts=group(d,arm,[(seed,stage)])
            assert len(pts)==10
            ax.scatter([r['gain_val'] for r in pts],[r['vs_fed'] for r in pts],
                       color=colors[stage],alpha=.78,edgecolors='white',linewidths=.5,
                       marker=('o','^')[seed],s=40,zorder=3)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0,labelsize=9,pad=5,colors='#435970')
    fig.text(.52,.085,'Reduction in held-out response error',ha='center',fontsize=11,color='#173048')
    fig.text(.023,.49,'Reduction in new-vs-old loss (nats)',va='center',rotation=90,fontsize=11,color='#173048')
    fig.savefig(output/'RESPONSE.png',dpi=175,facecolor='white',metadata={'Software':'Matplotlib'})
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--figure',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT)
    args=parser.parse_args()
    data=[typed(row) for row in read(ROOT/'CLIENTS.csv')]
    counts=[]
    for name in CANDIDATES[1:]:
        for seed,t in [('all','all'),*POINTS]:
            d=group(data,name,POINTS if t=='all' else [(seed,t)])
            assert len(d)==(60 if t=='all' else 10)
            counts.append(detail(d,name,seed,t))
    write(args.output,'DIRECTIONS.csv',counts)
    if args.figure:
        plot(data,args.output)
