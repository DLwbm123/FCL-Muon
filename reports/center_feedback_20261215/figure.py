"""Report the raw size of paired differences without pooling unequal stages."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from summarize import BASE, read


def draw(src=BASE):
    rows=[r for r in read(src/'PAIR.csv') if r['head']=='rebuilt']
    by={(int(r['seed']),int(r['stage']),r['reference']):r for r in rows}
    cols=[(i,t) for i in (0,1) for t in (2,5,10)]
    ns={(int(r['seed']),int(r['stage'])):int(r['v_n']) for r in read(src/'POINTS.csv')
        if r['head']=='rebuilt' and r['arm']=='H'}
    names=[('F','Original FedAvg'),('D','Previous dual-budget method'),('Z','Fixed centers'),
           ('L','Local center feedback only'),('S','Permuted remote classes'),
           ('W','Current centers only'),('R','Original input subspace')]
    ink='#16334b'
    muted='#516878'
    color=LinearSegmentedColormap.from_list('changes',['#a9472d','#f3f5f5','#077563'])
    limit=max([1]+[abs(int(by[s,t,a]['v_hits'])) for s,t in cols for a,_ in names])
    fig=plt.figure(figsize=(12.5,6))
    ax=fig.add_axes([.025,.107,.95,.702])
    ax.set_xlim(-3.82,8.15)
    ax.set_ylim(-.49,8.65)
    ax.set_axis_off()
    fig.text(.037,.912,'Do moving centers improve held-out decisions?',color=ink,weight='bold',fontsize=18)
    fig.text(.037,.846,'ImageNet-R    /    Training split only    /    Six first rounds    /    Statistics rebuilt from current support',
             color=muted,fontsize=11)
    ax.text(-3.69,8.04,'H minus each control',color=ink,weight='bold',fontsize=11)
    for i,(s,t) in enumerate(cols):
        x=i+(.17 if i>=3 else 0)
        ax.text(x+.5,8.04,f's{s}   T{t}',ha='center',color=ink,fontsize=10.2,weight='bold')
        ax.text(x+.5,7.48,'n = '+str(ns[s,t]),ha='center',color=muted,fontsize=9.5)
    ax.text(7.1,8.04,'Mean',ha='center',fontsize=11,color=ink,weight='bold')
    ax.text(7.1,7.48,'pp',ha='center',fontsize=10,color=muted)
    for j,(arm,label) in enumerate(names):
        y=6-j
        ax.text(-3.69,y+.46,arm,ha='left',va='center',color=ink,fontsize=11.2,weight='bold')
        ax.text(-3.32,y+.46,label,ha='left',va='center',color=muted,fontsize=10.6)
        avg=0
        for k,(s,t) in enumerate(cols):
            x=k+(.17 if k>=3 else 0)
            row=by[s,t,arm]
            n=int(row['v_hits'])
            avg+=float(row['v_acc'])/6
            face=color(.5+.5*n/limit)
            ax.add_patch(Rectangle((x+.025,y+.03),.95,.86,facecolor=face,edgecolor='none'))
            ax.text(x+.5,y+.46,f'{n:+}' if n else '0',color='white' if abs(n)>.62*limit else ink,
                    ha='center',va='center',fontsize=11.5,weight='bold')
        ax.text(7.1,y+.46,f'{avg:+.3f}' if abs(avg)>.0005 else '0.000',ha='center',va='center',
                color=ink,fontsize=11.5,weight='bold')
    fig.text(.037,.059,'Cells show extra correct predictions with H. The mean column gives each start equal weight.',
             color=muted,fontsize=10.5)
    fig.savefig(src/'PAIRED.png',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    draw()
