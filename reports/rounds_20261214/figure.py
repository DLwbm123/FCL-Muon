"""Seed trajectories and stage means. Input: published summaries only."""
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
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
    cohorts(source,output)


def cohorts(source,output):
    rows=read(source/'COHORT_GAPS.csv')
    gaps={(int(r['source']),int(r['stage'])):float(r['mean_pp']) for r in rows}
    net={int(r['source']):int(r['net']) for r in rows if int(r['stage'])==10}
    assert len(gaps)==55 and len(net)==10
    ink,light='#152A43','#536477'
    neg,pos='#A94124','#137F80'
    palette=LinearSegmentedColormap.from_list('delta',
            [neg,'#DF805B','#FAF1E7','#F0F4F8','#D7ECE9','#62BDB2',pos])
    fig,(ax,bars)=plt.subplots(1,2,figsize=(13.8,7.6),
                                     gridspec_kw={'width_ratios':[3.05,1]})
    fig.subplots_adjust(top=.74,bottom=.15,left=.083,right=.978,wspace=.065)
    fig.text(.037,.914,'At T10, the largest losses are in the earliest classes',
             fontsize=19,weight='bold',color=ink)
    fig.text(.038,.863,'ImageNet-R   /   Regression minus FedAvg   /   Three paired seeds',
             fontsize=11,color=light)
    ax.set_title('Accuracy change by evaluation stage (pp)',loc='left',
                 weight='bold',fontsize=12,pad=31)
    ax.set_xlim(.5,10.5)
    ax.set_ylim(10.5,.5)
    t=range(1,11)
    ax.set_xticks(t,[f'T{i}' for i in t])
    ax.set_yticks(t,[f'T{i}' for i in t])
    ax.set_ylabel('Stage when classes first appeared',labelpad=12,weight='bold')
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=7)
    for (i,j),v in gaps.items():
        u=max(-1.,min(1.,v/8))
        bg=palette((u+1)/2)
        ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=bg,edgecolor='white',lw=2.0))
        ax.text(j,i,f'{v:+.2f}' if abs(v)>=.005 else '0.00',
                ha='center',va='center',fontsize=10.7,
                color='white' if abs(v)>5.9 else ink,
                weight='bold' if j==10 else 'normal')
    bars.set_title('Net correct at T10',loc='left',weight='bold',fontsize=12,pad=31)
    bars.set_ylim(10.5,.5)
    bars.set_xlim(-212,86)
    bars.set_xticks([-150,-100,-50,0,50])
    bars.xaxis.tick_top()
    bars.set_yticks([])
    bars.tick_params(length=0,pad=7,labelsize=9)
    bars.axvline(0,c='#8C9FAE',lw=1)
    for i,v in net.items():
        color=neg if v<0 else pos
        bars.barh(i,v,color=color,height=.48)
        bars.text(v+(-5 if v<0 else 5),i,f'{v:+d}',va='center',
                  ha='right' if v<0 else 'left',fontsize=10.5,weight='bold',color=color)
    fig.text(.038,.077,'Cells show the mean change for each fixed group of 20 classes. Blank cells precede their introduction.',
             color=light,fontsize=10)
    fig.text(.038,.042,'Bars sum correct-prediction differences across seeds. A test image can appear once per seed.',
             color=light,fontsize=10)
    fig.savefig(output/'COHORTS.png',dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    draw(root,Path(sys.argv[1]) if len(sys.argv)>1 else root)
