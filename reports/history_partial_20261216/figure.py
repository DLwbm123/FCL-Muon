"""Render the observed first-round comparisons, one column per starting state."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BASE = Path(__file__).resolve().parent
points = [(s,t) for s in (0,2) for t in (3,6,8)]
ink, muted = '#16354b', '#556979'
cmap = LinearSegmentedColormap.from_list('paired', ['#e19072', '#f4f6f8', '#61baa8'])


def read(stem):
    with (BASE/(stem+'.csv')).open() as f:
        return list(csv.DictReader(f))


def draw():
    rows = {(int(x['seed']),int(x['stage']),x['reference']):x for x in read('PAIRS')}
    groups = [('E','Equal spectrum'),('U','Matched angle'),('X','Random subspace'),('D','Fixed AdamW')]
    fig = plt.figure(figsize=(11.6, 7), facecolor='white')
    fig.text(.037,.946,'History-guided partial equalization after one federated round',color=ink,
             fontweight='bold', fontsize=16)
    fig.text(.037,.902,'ImageNet-R     /     six starting states     /     changes in percentage points against each reference',
             fontsize=10.5,color=muted)
    dims = [('val_hits','New classes on held-out training data'),('old_hits','Old classes on the test set'),
            ('all_seen','All seen classes on the test set')]
    mats=[]
    for key, _ in dims:
        M=np.array([[float(rows[s,t,r][key]) for s,t in points] for r,_ in groups])
        mats.append(np.column_stack([M,M.mean(1)]))
    maximum = max(.01, max(abs(x).max() for x in mats))
    for lane, ((key, title), Z) in enumerate(zip(dims,mats)):
        ax=fig.add_axes([.219, .649-.28*lane, .742, .17])
        ax.set_title(title,fontsize=11,loc='left',pad=7,fontweight='bold',color=ink)
        ax.imshow(Z, cmap=cmap, vmin=-maximum, vmax=maximum, aspect='auto')
        for (i,j),y in np.ndenumerate(Z):
            label=f'{y:+.3f}' if abs(y)>=.0005 else '0.000'
            ax.text(j,i,label,ha='center',va='center',fontsize=10,color=ink,fontweight='bold' if j==6 else 'normal')
        ax.set_yticks(range(4),[v for _,v in groups])
        ax.set_xticks(range(7),[f'S{s} · T{t}' for s,t in points]+['Mean'])
        ax.tick_params(length=0,pad=6,labelsize=9.3,colors=muted)
        for y in (.5,1.5,2.5):
            ax.axhline(y,color='white',lw=1.5)
        for x in np.arange(.5,6):
            ax.axvline(x,color='white',lw=4 if x in (2.5,5.5) else 1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.037,.016,'Green favors history-guided partial equalization. Each mean gives equal weight to the six forks. '
             'S denotes seed, T denotes task.',color=muted,fontsize=9)
    fig.savefig(BASE/'EVIDENCE.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    draw()
