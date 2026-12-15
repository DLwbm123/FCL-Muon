"""Paper figure from aggregate, stage-level and seed-level tables, without user paths."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from summarize import HERE, read, primary

NAVY="#1A3248"
MID="#475F71"
GRID="#DCE4EA"
PAL={"D":"#00796B","H":"#AA4D20","G":"#415993","P":"#74698D","C":"#65747E","T":"#65747E"}
order="HCGTDP"
names=["Historical energy","Class input means","Birth derivative","Transport derivative","Signed mismatch","Shuffled pairing"]


def panel(ax,title,sub):
    ax.text(0,1.16,title,transform=ax.transAxes,fontsize=13,color=NAVY,fontweight="bold")
    ax.text(0,1.06,sub,transform=ax.transAxes,fontsize=9.6,color=MID)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0,pad=6,labelsize=10,colors=MID)
    ax.set_axisbelow(True)


def plot():
    seeds=primary(read('BY_SEED.csv'))
    stages=primary(read('BY_STAGE.csv'))
    rows=primary(read('SUMMARY.csv'))
    full=rows[0]
    assert len(stages)==9 and len(seeds)==3
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig=plt.figure(figsize=(12.6,5.55),facecolor='white')
    fig.text(.035,.929,"Can signed mismatch rank actual old-class errors?",color=NAVY,weight='bold',size=18)
    fig.text(.036,.865,"ImageNet-R     /     3 seeds     /     12 matched V updates per stage     /     old classes only",
             color=MID,size=11.3)
    ax=fig.add_axes([.178,.232,.286,.457])
    panel(ax,'A    Overall agreement','Percent correct     ·     dots show individual seeds')
    mx=max(65,max(float(r[m]) for r in seeds for m in order))
    mn=min(50,min(float(r[m]) for r in seeds for m in order))
    lo,hi=max(0,int(mn//5)*5-6),min(107,int(mx//5)*5+13)
    ax.set(xlim=(lo,hi),ylim=(-.65,5.65),yticks=list(range(6)),yticklabels=names[::-1])
    ax.xaxis.grid(color=GRID,lw=.7)
    ax.axvline(50,color='#9AA8B1',lw=1.1,ls='--')
    ax.axvline(65,color='#509C8F',lw=1.15,ls=':')
    for y,m in enumerate(order[::-1]):
        vs=[float(z[m]) for z in seeds]
        x=float(full[m])
        ax.plot([min(vs),max(vs)],[y,y],color=PAL[m],alpha=.5,lw=2)
        ax.scatter(vs,[y]*3,s=29,color=PAL[m],alpha=.58,lw=.6,edgecolors='white',zorder=3)
        ax.scatter([x],[y],marker='D',color=PAL[m],s=62,edgecolor='white',lw=.85,zorder=4)
        ax.text(hi+.2,y,f'{x:.1f}',va='center',ha='left',size=10.2,weight='bold',color=PAL[m])
    ax=fig.add_axes([.575,.232,.389,.457])
    panel(ax,'B    Per-stage agreement','T2 has one evaluable seed     ·     T3 to T10 have three')
    ax.set_xlim(1.8,10.2)
    ax.set_xticks(range(2,11),[f'T{i}' for i in range(2,11)])
    ax.grid(axis='y',color=GRID,lw=.7)
    ax.axhline(50,color='#9AA8B1',lw=1.1,ls='--')
    ax.axhline(65,color='#509C8F',lw=1.15,ls=':')
    lines=[]
    for m,shape in [('H','s'),('G','^'),('D','o')]:
        x=[int(r['stage']) for r in stages]
        ys=[float(r[m]) if r[m] else float('nan') for r in stages]
        lines.append(ax.plot(x,ys,color=PAL[m],lw=2.45 if m=='D' else 1.6,marker=shape,
                   markersize=6.3,markeredgewidth=.75,markeredgecolor='white',label=names[order.index(m)])[0])
    ax.margins(y=.13)
    ax.legend(handles=lines,ncol=3,frameon=False,fontsize=8.65,bbox_to_anchor=(.5,-.116),
              loc='upper center',columnspacing=1.2,handlelength=1.4,handletextpad=.5,labelcolor=MID)
    foot=f"{full['usable']} of {full['possible']} comparisons had unequal hit counts. Forecast ties score 0.5. Dashed line at 50%, dotted line at 65%."
    fig.text(.035,.05,foot,color=MID,fontsize=10)
    fig.savefig(HERE/'AGREEMENT.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot()
