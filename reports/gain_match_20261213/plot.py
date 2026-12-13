"""Static scientific figures for the report. No evaluation, interpolation or selection."""
from pathlib import Path
import csv
from statistics import fmean
import math

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
POINTS = [(s,t) for s in (0,1) for t in (2,5,10)]
INK, GREY, GRID = '#162E40','#526577','#E2E9ED'
BLUE, RED = '#145C9F','#B84A0F'
HEADS = [('rebuilt','Rebuilt head','o',BLUE),('frozen','Frozen head','s',RED)]
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'text.color':INK,
                     'axes.labelcolor':GREY, 'xtick.color':GREY, 'ytick.color':GREY})


def rows(name):
    with (HERE/(name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis='both',length=0,pad=5,labelsize=9)


def dots():
    index = {(r['head'],int(r['seed']),int(r['stage'])):r for r in rows('MATCH')
             if r['mode']=='own'}
    assert len(index)==12
    fig,axes = plt.subplots(1,3,figsize=(12.4,5.9))
    fig.subplots_adjust(left=.116,bottom=.15,top=.79,right=.98,wspace=.21)
    fig.text(.031,.932,'Regression versus the FedAvg step chosen on calibration images',weight='bold',size=15)
    fig.text(.031,.874,'ImageNet-R   /   First round   /   Accuracy difference in percentage points',
             size=10.3,color=GREY)
    handles = [Line2D([],[],marker=m,ms=7,ls='None',color=c,label=t) for _,t,m,c in HEADS]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.99,.899),
               frameon=False,ncol=2,fontsize=10,handletextpad=.35,columnspacing=1.25)
    metrics = [('v_acc','New classes on V'),('old_acc','Old classes on test'),
               ('new_acc','New classes on test')]
    lim = max(.41,1.2*max(abs(float(r[k])) for r in index.values() for k,_ in metrics))
    yy = [6.2,5.25,4.3,3.05,2.1,1.15]
    for i,(ax,(k,title)) in enumerate(zip(axes,metrics)):
        style(ax)
        ax.set(xlim=(-lim,lim),ylim=(-.48,6.79))
        ax.set_title(title,fontsize=11.4,weight='bold',color=INK,pad=11)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10],symmetric=True))
        ax.grid(axis='x',color=GRID,lw=.7)
        for y in (.55,3.67):
            ax.axhline(y,lw=.85,color=GRID)
        if not i:
            ax.axvspan(-.30,.30,ymin=(.55+.48)/(6.79+.48),color='#E4F2ED',zorder=0)
        ax.axvline(0,lw=1.05,color='#8CA4B2')
        ax.set_yticks(yy+[0])
        ax.set_yticklabels(([f'Seed {s}   T{t}' for s,t in POINTS]+['Signed mean']) if not i else [])
        for (h,_,m,c),offset in zip(HEADS,(.16,-.16)):
            x = [float(index[h,s,t][k]) for s,t in POINTS]
            ax.scatter(x,[y+offset for y in yy],s=39,marker=m,color=c,zorder=3)
            avg = fmean(x)
            ax.scatter(avg,offset,s=50,marker=m,color=c,zorder=3)
            shift = 7 if avg<=0 else -7
            ax.annotate(f'{avg:+.3f}',(avg,offset),xytext=(shift,0),textcoords='offset points',
                        ha='left' if shift>0 else 'right',va='center',fontsize=9.4,color=c)
    fig.text(.031,.036,'Positive values favor regression. Shading marks the ±0.30 pp per-start validation tolerance.',
             size=9.5,color=GREY)
    fig.savefig(HERE/'matching.png',dpi=180)
    plt.close(fig)


def curves():
    data = {}
    for r in rows('BY_POINT'):
        key = r['head'],int(r['seed']),int(r['stage'])
        data.setdefault(key,{})[r['arm']] = r
    assert len(data)==12
    fig,axes = plt.subplots(4,3,figsize=(12.4,10.7))
    fig.subplots_adjust(left=.12,bottom=.102,top=.866,right=.978,hspace=.38,wspace=.21)
    fig.text(.032,.956,'What changes as the FedAvg step grows?',size=16,weight='bold')
    fig.text(.032,.917,'Regression minus FedAvg   /   Accuracy difference in percentage points',
             color=GREY,size=10.4)
    series = [('v_acc',BLUE,'o','New classes on V'),('old_acc',RED,'s','Old classes on test')]
    handles = [Line2D([],[],color=c,marker=m,ms=5,lw=1.45,label=title) for k,c,m,title in series]
    handles += [Line2D([],[],color=INK,lw=1,ls='--',label='Step selected on Q')]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.988,.942),ncol=3,frameon=False,
               handletextpad=.5,columnspacing=1.15,fontsize=9.5)
    for i,(h,name,_,_) in enumerate(HEADS):
        for s in (0,1):
            row = axes[2*i+s]
            limit = max(abs(float(block['W'][metric])-float(v[metric]))
                        for (head,seed,_),block in data.items() if seed==s and head==h
                        for v in block.values() if v['scale'] for metric,*_ in series)
            limit = max(1.,math.ceil(limit*1.15*2)/2)
            for t,ax in zip((2,5,10),row):
                block = data[h,s,t]
                grid = sorted([r for r in block.values() if r['scale']],key=lambda r:float(r['scale']))
                w = block['W']
                x = [float(r['scale']) for r in grid]
                chosen = float(block[w['selected']]['scale'])
                assert 5<=len(grid)<=7 and chosen in x
                style(ax)
                ax.set(xlim=(.87,x[-1]+.11),ylim=(-limit,limit))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,2.5,5,10],symmetric=True))
                ax.set_xticks(range(1,int(x[-1]) + 1))
                ax.grid(axis='y',color=GRID,lw=.7)
                ax.axhline(0,color='#8CA4B2',lw=1.)
                ax.axvline(chosen,color=INK,ls='--',lw=.95)
                for k,c,m,title in series:
                    ax.plot(x,[float(w[k])-float(r[k]) for r in grid],color=c,marker=m,
                            lw=1.45,ms=4.7,markeredgewidth=.4,markeredgecolor='white')
                ax.set_title(f'T{t}',loc='left',color=INK,fontsize=10.8,weight='bold',pad=4)
                ax.set_title(f'Q pick  {chosen:.5g}×',loc='right',color=GREY,fontsize=9.5,pad=4)
                if t==2:
                    ax.set_ylabel(f'{name}\nSeed {s}',size=10.3,weight='bold',color=INK,labelpad=10)
    fig.text(.54,.05,'FedAvg multiplier',ha='center',size=10.4,weight='bold')
    fig.text(.54,.02,'Dots show actual evaluations. Lines join adjacent steps. Vertical scales are shared within rows.',
             ha='center',color=GREY,size=9.5)
    fig.savefig(HERE/'steps.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    dots()
    curves()
