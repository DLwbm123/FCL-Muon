"""Static report panels. Requires the checked aggregate CSVs only."""
import csv
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from criteria import POINTS

HERE=Path(__file__).resolve().parent
INK='#162F42'
GREY='#50677A'
GRID='#DDE6EB'
BLUE='#0069AA'
ORANGE='#B34413'
TEAL='#007365'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
                     'axes.labelcolor':GREY,'xtick.color':GREY,'ytick.color':GREY})


def get(filename,**select):
    with (HERE/filename).open(newline='') as f:
        keep=[r for r in csv.DictReader(f) if all(r[k]==v for k,v in select.items())]
    src={(int(r['seed']),int(r['stage'])):r for r in keep}
    assert len(keep)==len(src)==len(POINTS)
    return [src[pt] for pt in POINTS]


def labs():
    return [f'Seed {s}   T{t}' for s,t in POINTS]


def axes_style(ax):
    ax.tick_params(axis='both',length=0,pad=7,labelsize=9.3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)


def angles():
    obs=get('ROTATION.csv')
    y=np.arange(len(POINTS))
    fig,panels=plt.subplots(1,3,figsize=(12,5.35),gridspec_kw={'width_ratios':[1.45,1.15,1.]})
    fig.subplots_adjust(left=.111,right=.973,wspace=.27,top=.747,bottom=.168)
    fig.text(.028,.918,'Available rotation and deployed movement',weight='bold',size=16)
    fig.text(.028,.854,'ImageNet-R    /    Six first-round starts    /    MGSA after the calibration check',color=GREY,size=10.3)
    x=lambda name:np.array([float(r[name]) for r in obs])
    for i,(ax,title) in enumerate(zip(panels,('Mode angles','Response displacement','Weight update norm'),strict=True)):
        axes_style(ax)
        ax.set_title(title,x=0,loc='left',fontsize=11,weight='bold',pad=10)
        ax.set_ylim(5.6,-.64)
        ax.set_yticks(y,labels=labs() if not i else ['']*6)
        ax.axhline(2.5,color=GRID,lw=1.2)
        ax.grid(axis='x',color=GRID,lw=.65)
    ax=panels[0]
    ax.hlines(y,x('phi_deg_p5'),x('phi_deg_p95'),color='#95AFBC',lw=2)
    ax.hlines(y,x('phi_deg_p25'),x('phi_deg_p75'),color='#B7CFDA',lw=9)
    ax.plot(x('phi_deg_p50'),y,marker='|',mew=1.6,ms=13,ls='None',color=INK)
    ax.plot(x('mgsa_angle_med_deg'),y+.18,marker='D',ms=5,ls='None',color=TEAL)
    mx=np.ceil(x('phi_deg_p95').max()/10)*10
    ax.set_xticks(np.arange(0,mx+1,10 if mx<=60 else 20))
    ax.set_xlim(-1.8,mx+1)
    ax.set_xlabel('Degrees',labelpad=6)
    ax=panels[1]
    for col,label,color,marker,dy in (('dc','Current',BLUE,'o',-.09),('dh','History',ORANGE,'s',.09)):
        ax.scatter(x('mgsa_'+col+'_ratio')*100,y+dy,label=label,marker=marker,s=32,color=color)
    ax.set_xlim(-4,max(60,np.ceil(x('mgsa_dc_ratio').max()*10)*10+6,np.ceil(x('mgsa_dh_ratio').max()*10)*10+6))
    ax.set_xlabel('Relative to FedAvg (%)',labelpad=6)
    ax=panels[2]
    ax.axvline(1,color=GREY,lw=1.)
    val=x('mgsa_norm_BA_ratio')
    ax.hlines(y,1,val,color='#9AB8B4',lw=2.4)
    ax.plot(val,y,'o',color=TEAL,ms=5)
    for v,yy in zip(val,y,strict=True):
        ax.annotate(f'{v:.2f}×',(v,yy),xytext=(7,0),textcoords='offset points',va='center',size=9)
    ax.set_xlim(min(.75,np.min(val)*.94),np.max(val)*1.27)
    ax.set_xlabel('BA relative to FedAvg',labelpad=6)
    handles=[Line2D([],[],lw=6,color='#B7CFDA',label='Arc limit, IQR and 5–95% whiskers'),
             Line2D([],[],marker='|',ms=10,color=INK,ls='none',label='Arc median'),
             Line2D([],[],marker='D',ms=5,color=TEAL,ls='none',label='Deployed median'),
             *panels[1].get_legend_handles_labels()[0]]
    fig.legend(handles=handles,loc='lower center',ncol=5,frameon=False,columnspacing=2,
               handletextpad=.5,fontsize=9.2,bbox_to_anchor=(.5,-.006))
    fig.savefig(HERE/'angles.png',dpi=166)
    plt.close(fig)


def competition():
    data=get('PAIRS.csv',head='rebuilt',arm='mgsa',reference='F')
    fig,axes=plt.subplots(1,3,figsize=(12,5.52),gridspec_kw={'width_ratios':[1,1,1]})
    fig.subplots_adjust(left=.112,right=.973,top=.69,wspace=.13,bottom=.155)
    fig.text(.028,.921,'Which errors turned into correct predictions?',weight='bold',size=16)
    fig.text(.028,.86,'MGSA minus FedAvg    /    Rebuilt statistics head    /    Counts per start',color=GREY,size=10.3)
    labels=['New validation','Old test','New test']
    arrays=[]
    for g in ('v','old','new'):
        t=get('FLOWS.csv',head='rebuilt',arm='mgsa',group=g)
        matrix=np.array([[int(r[k]) for k in ('net_saved','net_other_hits','net_hits')] for r in t])
        assert np.array_equal(matrix[:,2],[int(r[g+'_net']) for r in data])
        arrays.append(matrix)
    palette=LinearSegmentedColormap.from_list('change',['#AB3E10','#FFFDFC','#006D63'])
    mx=max(1,np.max(np.abs(arrays)))
    norm=TwoSlopeNorm(0,-mx,mx)
    for i,(ax,arr) in enumerate(zip(axes,arrays,strict=True)):
        axes_style(ax)
        ax.imshow(arr,cmap=palette,norm=norm,interpolation='nearest',aspect='auto')
        ax.set_yticks(np.arange(6),labels=labs() if not i else ['']*6)
        ax.set_xticks([0,1,2],labels=['Direct','Other','Total'])
        ax.xaxis.tick_top()
        ax.set_title(labels[i],weight='bold',size=11,pad=13)
        ax.set_xticks(np.arange(-.5,3,1),minor=True)
        ax.set_yticks(np.arange(-.5,6,1),minor=True)
        ax.grid(which='minor',color='#FFFFFF',lw=1.8)
        ax.tick_params(which='minor',bottom=False,top=False,left=False)
        ax.axhline(2.5,color=GREY,lw=.9)
        for (row,col),n in np.ndenumerate(arr):
            ink='#FFFFFF' if abs(n)>.66*mx else INK
            ax.text(col,row,str(n) if n<=0 else f'+{n}',ha='center',va='center',
                    size=10.8,weight='bold' if col==2 else 'normal',color=ink)
        for j,n in enumerate(arr.sum(axis=0)):
            ax.text((j+.5)/3,-.068,f'{n:+d}' if n else '0',ha='center',va='center',
                    size=10,transform=ax.transAxes,weight='bold')
    fig.text(.095,.118,'Sum',ha='right',va='center',weight='bold',fontsize=9.5)
    fig.text(.028,.032,'Direct = rescued from the opposite group minus newly stolen hits.   Other = net changes involving within-group errors.',
             color=GREY,fontsize=9.5)
    fig.savefig(HERE/'competition.png',dpi=166)
    plt.close(fig)


if __name__=='__main__':
    angles()
    competition()
