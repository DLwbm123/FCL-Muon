"""Render the paired estimates in the report from the published tables."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np

from assess import BASE, read


INK='#133045'
MUTED='#566c79'
GRID='#d9e2e7'
STYLES=(('D','Peak and step limits','#624989','s'),
        ('Dh','D rescaled to match C in total historical response','#b7572b','^'),
        ('C','Every output direction constrained','#067568','o'))


def draw(src=BASE):
    data={(r['seed'],int(r['stage']),r['arm']):r for r in read(src/'POINTS.csv') if r['head']=='rebuilt'}
    keys=sorted((i,t) for i,t,a in data if a=='F')
    assert len(keys)==6
    y=np.arange(len(keys))[::-1]
    fig,axes=plt.subplots(1,3,figsize=(14.8,5.7))
    fig.subplots_adjust(left=.076,right=.978,bottom=.218,top=.693,wspace=.22)
    fig.text(.036,.91,'How much current-class accuracy survives tighter constraints?',fontsize=18,
             weight='bold',color=INK)
    fig.text(.036,.839,'ImageNet-R     /     First round only     /     Rebuilt statistics     /     Changes from FedAvg in percentage points',
             color=MUTED,fontsize=11)
    labels=['Held-out current classes','Test, current classes','Test, previous classes']
    for j,(ax,k) in enumerate(zip(axes,['v_acc','new_acc','old_acc'])):
        ticklabels=[f's{i}   T{t}' for i,t in keys]+['Mean']
        ax.set_yticks([*y,-1.28],ticklabels if j==0 else [])
        ax.tick_params(axis='both',labelsize=10,length=0,pad=7,colors=MUTED)
        ax.set_ylim(-1.82,len(y)-.39)
        ax.grid(axis='x',color=GRID,linewidth=.9)
        ax.set_axisbelow(True)
        ax.axvline(0,color=MUTED,lw=1.15)
        ax.axhline(2.5,color=GRID,ls='--',lw=1.)
        ax.axhspan(-1.82,-.65,facecolor='#eff4f5',zorder=-2)
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.text(0,1.13,labels[j],transform=ax.transAxes,fontsize=13,weight='bold',color=INK)
        ax.text(0,1.035,'Accuracy change, pp',transform=ax.transAxes,fontsize=10.2,color=MUTED)
        for (a,_,color,symbol),dy in zip(STYLES,[.237,0,-.237]):
            x=np.array([float(data[i,t,a][k])-float(data[i,t,'F'][k]) for i,t in keys])
            values=np.r_[x,x.mean()]
            yy=np.r_[y,-1.28]+dy
            ax.hlines(yy,0,values,color=color,lw=2)
            ax.scatter(values,yy,s=29,marker=symbol,color=color,zorder=3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:+g}' if v else '0'))
        ax.margins(x=.12)
    handles=[Line2D([0],[0],marker=m,markersize=7,color=c,linestyle='None')
             for _,_,c,m in STYLES]
    fig.legend(handles,[a+'   '+label for a,label,_,_ in STYLES],frameon=False,ncol=3,
               loc='lower center',bbox_to_anchor=(.51,.035),labelcolor=INK)
    fig.savefig(src/'PAIRED.png',dpi=144,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw()
