"""Endpoint-level charts from the published scalar tables."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from tables import BASE,read


def draw(src=BASE):
    cert=read(src/'CERTIFICATE.csv')
    rows=read(src/'POINTS.csv')
    keys=[(r['seed'],r['stage']) for r in cert]
    data={(r['seed'],r['stage'],r['arm']):r for r in rows if r['head']=='rebuilt'}
    def val(a,k):
        return np.array([float(data[i,t,a][k]) for i,t in keys])
    def gap(a,k):
        return val(a,k)-val('F',k)
    ink='#152d43'
    grey='#536777'
    teal='#087968'
    purple='#65508a'
    red='#ae4f32'
    muted='#dbe4e9'
    fig,axes=plt.subplots(1,3,figsize=(14.6,5.2))
    fig.subplots_adjust(left=.068,right=.975,bottom=.21,top=.68,wspace=.22)
    fig.text(.035,.91,'One physical step budget, three ways to spend it',fontsize=18.5,weight='bold',color=ink)
    fig.text(.035,.84,'ImageNet-R    /    First communication round at each start    /    Rebuilt statistics    /    Ten clients',color=grey,fontsize=11)
    y=np.arange(len(keys))[::-1]
    for j,ax in enumerate(axes):
        ax.set_yticks(y,[f's{i}   T{t}' for i,t in keys] if j==0 else [])
        ax.tick_params(axis='both',labelsize=10,length=0,pad=6,colors=grey)
        ax.set_ylim(-.6,len(y)-.4)
        ax.grid(axis='x',color=muted,linewidth=.9)
        ax.set_axisbelow(True)
        ax.axvline(0,color=grey,lw=1.2)
        ax.axhline(2.5,color=muted,ls='--',lw=1.)
        for edge in ax.spines.values():
            edge.set_visible(False)
        title=['A   Held-out current classes','B   Test, current classes','C   Test, previous classes'][j]
        ax.text(0,1.17,title,transform=ax.transAxes,fontsize=13,weight='bold',color=ink)
        ax.text(0,1.06,'Accuracy change from FedAvg, pp',transform=ax.transAxes,fontsize=10.4,color=grey)
        for a,shift,c,m in [('J',.205,purple,'s'),('U',0,red,'^'),('D',-.205,teal,'o')]:
            x=gap(a,['v_acc','new_acc','old_acc'][j])
            ax.hlines(y+shift,0,x,color=c,lw=2)
            ax.scatter(x,y+shift,s=31,marker=m,color=c,zorder=3)
        ax.margins(x=.12)
    handles=[Line2D([0],[0],marker=m,markersize=7,color=c,linestyle='None')
             for c,m in [(purple,'s'),(red,'^'),(teal,'o')]]
    fig.legend(handles,['J   Rescale after solving','U   Physical budget only, gain over FedAvg',
                        'D   Both budgets, gain over FedAvg'],frameon=False,ncol=3,
               loc='lower center',bbox_to_anchor=(.50,.028),labelcolor=ink)
    fig.savefig(src/'PAIRED.png',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw()
