"""Draw the six paired endpoint comparisons from the released CSVs."""
from pathlib import Path
import sys
from statistics import mean
from math import ceil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from report import read, POINTS, key

INK='#172F46'
TEXT='#435C72'
BLUE='#295F9B'
TEAL='#007870'
RUST='#B94B2C'
GRAY='#E7ECF1'
BAND='#E6F3EE'
METRICS=(('v_acc','New • held out'), ('new_acc','New • test'),
         ('old_acc','Old • test'),('old_retention','Old • retention'),('all_seen','All seen • test'))
NAMES=[('W','Ordinary regression'),('M','Weight matched'),('C','Current matched'),
       ('H','History matched'),('D','Spectral constraint'),('Y','Current matched to D'),
       ('L','Regression in layers 1–11'),('T','Regression in layer 12')]


def layout(title,subtitle,nrows,left):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
        'xtick.color':TEXT,'ytick.color':TEXT,'axes.spines.top':False,
        'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.left':False})
    fig,axes=plt.subplots(1,len(METRICS),figsize=(15.8,7.1))
    fig.subplots_adjust(left=left,right=.98,top=.738,bottom=.205,wspace=.16)
    fig.text(.037,.912,title,weight='bold',size=20)
    fig.text(.038,.853,subtitle,size=11,color=TEXT)
    for i,ax in enumerate(axes):
        ax.set_title(METRICS[i][1],fontsize=12,weight='bold',color=INK,pad=13)
        ax.tick_params(length=0,pad=7,labelsize=9.5)
        ax.set_ylim(nrows-.50,-.50)
        ax.axvline(0,c='#71899B',lw=.85,zorder=1)
        ax.set_yticks([])
    return fig,axes


def radius(values,floor,unit):
    return max(floor,ceil(1.10*max(map(abs,values))/unit)*unit)


def label(x):
    return '0.000' if abs(x)<.0005 else f'{x:+.3f}'.replace('-','−')


def paired(src,out):
    data={(r['head'],key(r)):r for r in read(src/'PAIRS.csv')
          if r['arm']=='D' and r['against']=='H'}
    assert len(data)==12
    keys=[*POINTS,'mean']
    fig,axes=layout('Spectral constraint vs. a scalar at the same history budget',
        'ImageNet-R     /     D minus H, percentage points     /     Each row starts from the same 10 client updates',7,.133)
    labels=[f'Seed {s}   T{t}' for s,t in POINTS]+['Mean']
    for ax,(metric,_) in zip(axes,METRICS):
        main=[data['rebuilt',p][metric] for p in POINTS]
        aux=[data['frozen',p][metric] for p in POINTS]
        main.append(mean(main))
        aux.append(mean(aux))
        lim=radius(main+aux,.4 if metric=='v_acc' else .15,.1 if metric=='v_acc' else .05)
        if metric=='v_acc':
            ax.axvspan(-.30,.30,color=BAND,zorder=-3)
        ax.axhline(2.5,color=GRAY)
        ax.axhspan(5.53,6.49,color='#E9F0F8',zorder=-1)
        for i,(x,y) in enumerate(zip(main,aux)):
            ax.plot([x,y],[i,i],color='#A6B9C9',lw=2,zorder=2)
            ax.plot(y,i,marker='s',ms=6.8,mec=RUST,mew=1.55,mfc='white',zorder=3)
            ax.plot(x,i,marker='o',ms=5.9,mec='white',mew=.6,mfc=BLUE,zorder=4)
        ax.set_xlim(-lim,lim)
        labels_x=ax.set_xticks([-lim,0,lim],[f'−{lim:.2f}','0',f'+{lim:.2f}'])
        labels_x[0].label1.set_ha('left')
        labels_x[2].label1.set_ha('right')
        ax.text(.5,-.155,'Rebuilt mean  '+label(main[-1]),ha='center',transform=ax.transAxes,
                color=BLUE,weight='bold',fontsize=10.5)
    axes[0].set_yticks(range(len(keys)),labels)
    marks=[Line2D([],[],color=BLUE,marker='o',lw=0,label='Rebuilt head (primary)'),
           Line2D([],[],color=RUST,marker='s',mfc='white',lw=0,label='Frozen head'),
           Patch(facecolor=BAND,label='Held-out proximity band (±0.30 pp per endpoint)')]
    fig.legend(handles=marks,loc='lower left',bbox_to_anchor=(.029,.021),ncol=3,
               frameon=False,handletextpad=.5,columnspacing=2,fontsize=10.5)
    fig.savefig(out/'PAIRED.png',dpi=150,facecolor='white')
    plt.close(fig)


def overview(src,out):
    data={r['arm']:r for r in read(src/'SUMMARY.csv')
          if r['sample']=='all' and r['head']=='rebuilt'}
    fig,axes=layout('Which updates retain old classes while learning new ones?',
        'ImageNet-R     /     Change from FedAvg, percentage points     /     Rebuilt head     /     Six equally weighted first rounds',len(NAMES),.226)
    for ax,(metric,_) in zip(axes,METRICS):
        values=[data[a][metric]-data['F'][metric] for a,_ in NAMES]
        lim=radius(values,.1,.05)
        ax.set_xlim(-lim,lim)
        ax.set_xticks([])
        ax.axhspan(2.53,4.47,color='#EFF4F9',zorder=-1)
        ax.axhline(5.5,color=GRAY)
        for i,x in enumerate(values):
            color=(TEAL if x>0 else RUST) if abs(x)>1.e-9 else TEXT
            ax.barh(i,x,height=.47,color=color,alpha=.19)
            ax.text(.5,i,label(x),transform=ax.get_yaxis_transform(),color=color,ha='center',
                    va='center',size=11,weight='bold' if i in (3,4) else 'normal',
                    bbox=dict(facecolor='white',edgecolor='none',boxstyle='round,pad=.11',alpha=.91))
        ax.text(.5,-.083,f"FedAvg  {data['F'][metric]:.3f}%",ha='center',
                transform=ax.transAxes,color=TEXT,size=10.5)
    axes[0].set_yticks(range(len(NAMES)),[f'{name}   ({a})' for a,name in NAMES])
    axes[0].tick_params(axis='y',labelsize=10.5)
    fig.text(.038,.069,'Each column uses its own scale. Green indicates a gain, orange a loss. Shaded rows share the same history budget.',color=TEXT,size=10.5)
    fig.text(.038,.036,'Retention uses old images classified correctly at the zero-update start. All seen combines old and new test images at each endpoint.',color=TEXT,size=10)
    fig.savefig(out/'COMPARISON.png',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    src=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent
    out=Path(sys.argv[1]) if len(sys.argv)>1 else src
    paired(src,out)
    overview(src,out)
