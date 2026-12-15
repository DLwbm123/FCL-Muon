"""Small, paper-friendly plots from the public aggregate tables only."""
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from assemble import read


C = {'rrs': '#096C63', 'pca': '#AD4C28', 'adamw':'#3B5986', 'equal':'#087F70'}
INK = '#162C40'
GREY = '#4D6073'
GRID = '#DFE7EC'


def panel(ax, title, sub):
    ax.text(0,1.17,title,transform=ax.transAxes,color=INK,size=14,weight='bold')
    ax.text(0,1.06,sub,transform=ax.transAxes,color=GREY,size=10.2)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GREY,length=0,pad=7,labelsize=10)
    ax.grid(axis='y',color=GRID,lw=.8)
    ax.margins(y=.24)
    for spine in ax.spines.values():
        spine.set_visible(False)


def lines(ax, index, series, fmt, xlabels, color, marker):
    for x, values in zip(index,series):
        ax.plot([x,x],[min(values),max(values)],lw=2,color=color,alpha=.5)
        ax.scatter([x]*len(values),values,s=18,alpha=.45,color=color,edgecolor='white',lw=.4)
        ax.scatter([x],[mean(values)],s=70,color=color,marker=marker,edgecolor='white',lw=1,zorder=4)
        ax.annotate(fmt.format(mean(values)),(x,max(values)),xytext=(0,8),textcoords='offset points',
                    ha='center',color=color,weight='bold',fontsize=9)
    ax.set_xlim(-.48,len(xlabels)-.52)
    ax.set_xticks(range(len(xlabels)),xlabels)


def keys(ax, colors, labels):
    handles=[Line2D([],[],lw=0,color=C[c],marker=m,markersize=7) for c,m in zip(colors,('o','D'))]
    ax.legend(handles,labels,loc='lower left',bbox_to_anchor=(0,-.33),ncol=2,frameon=False,
              fontsize=10,labelcolor=INK,handlelength=1,borderaxespad=0)


def plot(root):
    p=read(root/'PAIRED.csv')
    e=read(root/'ERROR.csv')
    counts=read(root/'PER_STAGE.csv')
    vals={(r['basis'],r['cell'],int(r['seed'])):float(r['aia2']) for r in p if r['dataset']=='ir'}
    err={(r['arm'],int(r['seed'])):r for r in e if r['dataset']=='ir' and r['basis']=='rrs'
         and r['mode']=='oat64' and r['arm'] in C}
    raw={(r['basis'],r['cell'],int(r['seed']),int(r['stage']),r['arm']):100*int(r['hits'])/int(r['samples'])
         for r in counts if r['dataset']=='ir' and r['arm'] in C}
    fig,axes=plt.subplots(2,2,figsize=(13.6,9.6))
    fig.subplots_adjust(left=.063,right=.973,top=.80,bottom=.129,hspace=.76,wspace=.21)
    fig.text(.054,.946,'Subspace choice and historical statistics',weight='bold',size=22,color=INK)
    fig.text(.055,.908,'ImageNet-R     /     10 synchronous clients     /     Dirichlet 0.05     /     3 paired seeds     /     stages 2–10',
             size=11.5,color=GREY)
    a,b,c,d=axes.flat
    panel(a,'A    Equal-spectrum gain over AdamW','All-seen accuracy difference (pp). Each column replaces old statistics.')
    a.axhline(0,color=GREY,lw=1)
    for basis,offset,marker in [('rrs',-.155,'o'),('pca',.155,'D')]:
        points=[[vals[basis,cell,s] for s in range(3)] for cell in ('actual','center','scatter','joint')]
        lines(a,[i+offset for i in range(4)],points,'{:+.2f}',
              ['Deployed','Centers','Scatter','Both'],C[basis],marker)
    keys(a,['rrs','pca'],['RRS','Current-task PCA'])
    panel(b,'B    Basis interaction over time','RRS gain minus PCA gain, per stage (pp).')
    b.axhline(0,color=GREY,lw=1)
    times=list(range(2,11))
    for cell,col,mark,lab in [('actual',INK,'o','Deployed'),('joint','#995328','D','Both recomputed')]:
        def diff(basis,s,t):
            return raw[basis,cell,s,t,'equal']-raw[basis,cell,s,t,'adamw']
        points=[mean(diff('rrs',s,t)-diff('pca',s,t) for s in range(3)) for t in times]
        b.plot(times,points,marker=mark,lw=2,markersize=5,color=col,label=lab)
    b.set_xticks(times,[f'T{t}' for t in times])
    b.legend(loc='lower left',bbox_to_anchor=(0,-.33),ncol=2,frameon=False,fontsize=10,labelcolor=INK,borderaxespad=0)
    panel(c,'C    Old class centers in RRS','Root mean square length, before and after one drift prediction.')
    panel(d,'D    Held-out prediction in RRS','Residual energy divided by current feature drift energy. Lower is better.')
    for arm,offset,marker in [('adamw',-.14,'o'),('equal',.14,'D')]:
        for ax,fields,labels in [(c,('raw_rms','residual_rms'),['Original drift','Residual']),
                                 (d,('client_ratio','random_ratio','conditional_ratio'),
                                    ['Client','Size matched','Label matched'])]:
            points=[[float(err[arm,s][field]) for s in range(3)] for field in fields]
            lines(ax,[i+offset for i in range(len(fields))],points,'{:.3f}',labels,C[arm],marker)
    for ax in (c,d):
        keys(ax,['adamw','equal'],['AdamW','Equal spectrum'])
    fig.text(.055,.026,'Large markers show means. Vertical lines span the three seeds. Recomputed statistics use past training images for evaluation only.',
             color=GREY,size=10)
    fig.savefig(root/'EVIDENCE.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(Path(__file__).resolve().parent)
