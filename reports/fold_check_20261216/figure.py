"""Plot only the released counts. Requires NumPy and Matplotlib."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from summarize import ROOT, read

def figure():
    s=read('STAGES')
    summary=read('SUMMARY')
    table={r['arm']:r for r in summary}
    best=s[0]['best']
    key=lambda k:np.array([float(r[k]) if r[k]!='' else np.nan for r in s])
    ink='#162D42'; muted='#465F70'; teal='#00796C'; blue='#28689B'; red='#B64427'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
                         'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,
                         'axes.spines.top':False,'axes.spines.bottom':False,
                         'axes.spines.right':False,'axes.spines.left':False})
    fig=plt.figure(figsize=(12.5,7.0),facecolor='white')
    fig.text(.065,.938,'Do the selected directions transfer to held-out images?',fontsize=18,fontweight='bold')
    fig.text(.065,.893,'ImageNet-R   /   seed 0   /   fixed T1 encoder   /   training split only',fontsize=11,color=muted)
    fig.text(.065,.806,'1   All-seen accuracy change',fontsize=13,fontweight='bold')
    fig.text(.065,.765,f'G vs. strongest prespecified comparator ({best}), percentage points',color=muted)
    fig.text(.56,.806,'2   Squared-loss reduction',fontsize=13,fontweight='bold')
    fig.text(.56,.765,'G vs. final-layer ridge (A), in thousandths',color=muted)
    xs=key('stage')
    ax=fig.add_axes([.072,.232,.402,.468])
    ax2=fig.add_axes([.57,.232,.391,.468])
    for a in [ax,ax2]:
        a.set_xticks(xs,[f'T{i}' for i in range(2,11)])
        a.set_xlim(1.43,10.57)
        a.tick_params(length=0,pad=6)
        a.yaxis.set_major_locator(MaxNLocator(nbins=6))
        a.grid(axis='y',color='#e1eaf0',linewidth=.85)
        a.set_axisbelow(True)
        a.axhline(0,color='#708693',lw=1.1,zorder=1)
    y=key('G_minus_best')
    ax.bar(xs,y,width=.64,color=[teal if v>=0 else red for v in y])
    ax.margins(y=.23)
    for xt,v in zip(xs,y):
        ax.annotate(f'{v:+.2f}',xy=(xt,v),xytext=(0,5 if v>=0 else -5),textcoords='offset points',
                    fontsize=8.8,ha='center',va='bottom' if v>=0 else 'top',color=ink)
    for k,color,mark,label,ls in [('old_predicted',teal,'','Fold, old','--'),('new_predicted',blue,'','Fold, new',':'),
                                  ('old_audit_gain',teal,'o','Audit, old','-'),('new_audit_gain',blue,'s','Audit, new','-')]:
        ax2.plot(xs,key(k)*1e3,marker=mark,color=color,lw=1.7,linestyle=ls,label=label,ms=4.8)
    ax2.margins(y=.12)
    ax2.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.115),frameon=False,fontsize=9)
    fig.text(.065,.108,f'Mean change   {np.mean(y):+.3f} pp',fontweight='bold',color=teal if y.mean()>0 else red,fontsize=13)
    fig.text(.065,.052,'Higher is better in both panels.  T1 remains a competitor.  No held-out old images are available at T2.',fontsize=9.3,color=muted)
    fig.savefig(ROOT/'EVIDENCE.png',dpi=154)
    plt.close(fig)

if __name__=='__main__':
    figure()
