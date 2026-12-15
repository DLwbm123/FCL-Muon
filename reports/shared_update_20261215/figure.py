"""Show the same six starts before and after the norm match, with paired hit changes."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from report import BASE,read


def draw(src=BASE):
    cert=read(src/'CERTIFICATE.csv')
    rows=read(src/'POINTS.csv')
    index={(r['seed'],r['stage'],r['head'],r['arm']):r for r in rows}
    keys=[(r['seed'],r['stage']) for r in cert]
    def val(k):
        return 100*np.array([float(r[k]) for r in cert])
    def diff(arm,other='F'):
        return np.array([float(index[i,t,'rebuilt',arm]['v_acc'])-float(index[i,t,'rebuilt',other]['v_acc']) for i,t in keys])
    ink='#142e42'
    grey='#536777'
    teal='#087968'
    plum='#65508a'
    red='#b45537'
    muted='#dae4e7'
    fig,axes=plt.subplots(1,3,figsize=(14.2,5.0))
    fig.subplots_adjust(left=.07,right=.98,bottom=.21,top=.68,wspace=.24)
    fig.text(.035,.91,'What survives a physical step-size match?',fontsize=19,weight='bold',color=ink)
    fig.text(.035,.84,'ImageNet-R    /    First communication round at each start    /    Rank 32    /    Ten clients',color=grey,fontsize=11)
    y=np.arange(len(keys))[::-1]
    for j,ax in enumerate(axes):
        ax.set_yticks(y,[f's{i}   T{t}' for i,t in keys] if j==0 else [])
        ax.tick_params(axis='both',labelsize=10,length=0,pad=6,colors=grey)
        ax.set_ylim(-.6,len(y)-.4)
        ax.grid(axis='x',color=muted,linewidth=.9)
        ax.set_axisbelow(True)
        if len(keys)==6:
            ax.axhline(2.5,color=muted,ls='--',lw=.9)
        for edge in ax.spines.values():
            edge.set_visible(False)
        title=['A   Spectral limit only','B   Matched to FedAvg','C   Held-out accuracy'][j]
        sub=['Worst predicted fraction, %','Worst predicted fraction, %','Rebuilt head, change in pp'][j]
        ax.text(0,1.17,title,transform=ax.transAxes,fontsize=13,weight='bold',color=ink)
        ax.text(0,1.06,sub,transform=ax.transAxes,fontsize=10.5,color=grey)
    for ax,v1,v2 in [(axes[0],val('Rhi'),val('Jlo')),(axes[1],val('R_fraction'),val('J_fraction'))]:
        ax.hlines(y,v1,v2,color='#96a8af',lw=2)
        ax.scatter(v1,y,s=46,color=plum,marker='s',zorder=3)
        ax.scatter(v2,y,s=53,color=teal,zorder=4)
        ax.margins(x=.17)
    a=axes[2]
    a.axvline(0,color=grey,lw=1.1)
    for u,w,shift,col in [('J','R',.105,teal),('J','F',-.105,red)]:
        z=diff(u,w)
        a.hlines(y+shift,0,z,color=col,lw=2.5)
        a.scatter(z,y+shift,s=33,color=col,zorder=3)
    a.margins(x=.15)
    def handle(color,marker):
        return Line2D([0],[0],marker=marker,markersize=7,color=color,linestyle='None')
    fig.legend([handle(plum,'s'),handle(teal,'o')],['Fixed basis (upper bound in A)','Joint basis (feasible in A)'],
               frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(.04,.028),labelcolor=ink)
    fig.legend([handle(teal,'o'),handle(red,'o')],['J vs R','J vs FedAvg'],frameon=False,ncol=2,
               loc='lower right',bbox_to_anchor=(.98,.028),labelcolor=ink)
    fig.savefig(src/'PAIRED.png',dpi=170,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw()
