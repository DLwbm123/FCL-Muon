"""Seed-wise differences and equal means, without treating shared images as independent."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager,ticker
from matplotlib.lines import Line2D

base=Path(__file__).resolve().parent
with (base/'MEANS.csv').open() as f:
    data={(r['seed'],r['arm']):r for r in csv.DictReader(f)}
font=next((f for f in ['Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei','Arial Unicode MS','PingFang HK']
           if f in {v.name for v in font_manager.fontManager.ttflist}),None)
def label(c,e):
    return c if font else e
plt.rcParams.update({'font.family':[font,'DejaVu Sans'] if font else ['DejaVu Sans'],
                     'axes.unicode_minus':False,'text.color':'#1a3747','axes.labelcolor':'#1a3747',
                     'xtick.color':'#556778','ytick.color':'#1a3747','font.size':12})
arms='JREKGD'
names=[label('新基 + 本端','Joint'),label('新基 + 原等谱','Basis only'),
       label('原基 + 原等谱','Original'),label('先池化 K','Pooled K'),
       label('同空间换基','Gauge'),label('缩步 AdamW','Scaled AdamW')]
panels=[('val_hits',label('留出新类','Held-out new')),('old_hits',label('测试旧类','Test old')),
        ('new_hits',label('测试新类','Test new')),('all_seen',label('测试总体','Test all'))]
fig,axs=plt.subplots(1,len(panels),figsize=(16,6.7),sharey=True)
fig.subplots_adjust(left=.17,right=.977,top=.737,bottom=.184,wspace=.22)
fig.text(.028,.924,label('改变共享基底后，准确率变了多少？','How much did the shared basis change accuracy?'),fontsize=21,weight='bold')
fig.text(.028,.852,label('相对 W（原 RRS + 本端加权等谱）的变化，单位为百分点。正值更好。','Differences from W (original RRS with local weighting) in pp. Higher is better.'),fontsize=13,color='#456172')
fig.legend([Line2D([],[],marker='o',ms=6,color='#8b9da8',linestyle='None'),
            Line2D([],[],marker='D',ms=8,color='#00746e',linestyle='None')],
           [label('单种子均值','Seed mean'),label('三种子均值','Three-seed mean')],frameon=False,
           ncol=2,loc='upper right',bbox_to_anchor=(.985,.967))
for ax,(field,title) in zip(axs,panels):
    ax.axhspan(4.5,5.5,color='#e6f3f3')
    ax.axvline(0,lw=1.1,color='#788b99')
    for i,m in enumerate(arms):
        y=5-i
        color='#00746e' if m=='J' else '#455f76'
        diff=lambda s:float(data[s,m][field])-float(data[s,'W'][field])
        seed=[diff(str(s)) for s in range(3)]
        avg=diff('all')
        ax.hlines(y,min(seed),max(seed),color='#b1c3ce',lw=1.3)
        ax.scatter(seed,[y]*3,marker='o',s=29,fc='#93aaba',ec='white',lw=.5,zorder=3)
        ax.scatter(avg,y,marker='D',s=70,fc=color,ec='white',lw=.7,zorder=4)
        ax.annotate(f'{avg:+.3f}' if abs(avg)>=.0005 else f'{avg:+.4f}',(avg,y),
                    xytext=(0,10),textcoords='offset points',ha='center',fontsize=10,
                    color=color,weight='bold' if m=='J' else 'normal')
    ax.margins(x=.19)
    ax.set_ylim(-.55,5.62)
    ax.set_yticks(np.arange(5,-1,-1),[m+'   '+s for m,s in zip(arms,names)])
    ax.set_title(title,fontsize=14,pad=15)
    ax.tick_params(length=0,pad=8)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
    ax.grid(axis='x',lw=.65,alpha=.3,color='#829aa8')
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
axs[0].get_yticklabels()[0].set_color('#00746e')
fig.text(.028,.061,label('ImageNet-R · 各种子在 T4、T7、T9 各做一轮。线段表示三个种子均值的范围。各列横轴尺度不同，九点平均不能替代完整 AIA。',
                       'ImageNet-R, one round each at T4, T7 and T9. Lines span the seed means. Scales differ. These are not full trajectories.'),color='#456172')
fig.savefig(base/'EVIDENCE.png',dpi=175,facecolor='white')
