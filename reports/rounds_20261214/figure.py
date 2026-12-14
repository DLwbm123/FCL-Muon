"""Seed trajectories and stage means. Input: published summaries only."""
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from analyze import read


def draw(source,output):
    data=read(source/'PAIRED.csv')
    t=list(range(2,11))
    seeds=(0,1,2)
    assert len(data)==len(t)*len(seeds)
    curves={(int(x['stage']),int(x['seed'])):x for x in data}
    color=['#137F80','#C26920','#6655A4']
    ink='#152A43'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False,
                         'text.color':ink,'xtick.color':'#536477','ytick.color':'#536477'})
    fig,axs=plt.subplots(2,3,figsize=(14.2,8.0))
    fig.subplots_adjust(top=.795,bottom=.155,left=.064,right=.977,wspace=.255,hspace=.46)
    fig.text(.064,.922,'Does ordinary regression retain old classes over time?',size=20,weight='bold')
    fig.text(.065,.873,'ImageNet-R   /   Regression minus FedAvg   /   Percentage points   /   Higher is better',size=11)
    items=[('all_pp','All seen classes'),('old_pp','Old classes'),('new_pp','New classes'),
           ('common_keep_pp','Same previously correct images'),('old_within_pp','Old classes, old candidates only'),
           ('t1_accuracy_pp','Fixed T1 test cohort')]
    for ax,(key,title) in zip(axs.flat,items,strict=True):
        ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=12)
        ax.axvspan(7.5,10.4,facecolor='#EDF3F8',zorder=-10)
        ax.axhline(0,c='#657689',lw=.95,ls=(0,(4,3)),zorder=-1)
        ax.grid(axis='y',color='#DDE4EA',lw=.6)
        ax.set_axisbelow(True)
        for i in seeds:
            ax.plot(t,[float(curves[j,i][key]) for j in t],lw=1.25,c=color[i],alpha=.76)
        ax.plot(t,[mean(float(curves[j,i][key]) for i in seeds) for j in t],
                c=ink,lw=2.6,marker='o',ms=4.7)
        ax.set_xlim(1.7,10.35)
        ax.margins(y=.12)
        ax.set_xticks(t,[f'T{j}' for j in t])
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
    marks=[Line2D([0],[0],color=c,lw=2,label=f'Seed {i}') for i,c in enumerate(color)]
    marks.append(Line2D([0],[0],color=ink,lw=2.6,marker='o',label='Mean'))
    fig.legend(handles=marks,loc='upper right',bbox_to_anchor=(.98,.905),ncol=4,
               frameon=False,columnspacing=1.3,fontsize=10)
    fig.text(.064,.063,'Shading marks T8-T10. Retention uses old images both methods classified correctly at the previous stage.',fontsize=10,color='#536477')
    fig.savefig(output/'TRAJECTORIES.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    draw(root,Path(sys.argv[1]) if len(sys.argv)>1 else root)
