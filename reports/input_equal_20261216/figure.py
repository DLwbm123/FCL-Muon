"""Paired first-round readout and same-proposal shadow results."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager, ticker
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parent
fonts={f.name for f in font_manager.fontManager.ttflist}
font=next((n for n in ['Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei','Arial Unicode MS','PingFang HK'] if n in fonts),None)
zh=font is not None
def tr(c,e):
    return c if zh else e


def data(file):
    with (root/(file+'.csv')).open() as f:
        return {(int(r['seed']),int(r['stage']),r['arm']):r for r in csv.DictReader(f)}


plt.rcParams.update({'font.family':([font,'DejaVu Sans'] if zh else ['DejaVu Sans']),
                     'font.size':11,'axes.unicode_minus':False,'axes.edgecolor':'#bcc7cf',
                     'text.color':'#18354b','axes.labelcolor':'#18354b',
                     'xtick.color':'#475c6c','ytick.color':'#18354b'})
sh=data('SHADOW_STAGE')
paired=(root/'PER_STAGE.csv').is_file()
main=data('PER_STAGE') if paired else None
keys=[(seed,t) for seed in range(3) for t in (4,7,9)]
assert len(sh)==36
y=np.array([10,9,8,6.5,5.5,4.5,3,2,1,-.65])
arms=[('W','#007c76','o',tr('本端','Local')),('P','#c56a14','s',tr('池化','Pooled')),('X','#697d99','^',tr('打乱','Shuffled'))]
panels=[('val_reduction_pct',tr('留出响应误差降幅  (%)','Held-out error reduction  (%)'))]
if paired:
    panels.extend([('val',tr('留出新类准确率变化  (pp)','Held-out new accuracy  (pp)')),
                   ('old',tr('测试旧类准确率变化  (pp)','Old test accuracy  (pp)')),
                   ('new',tr('测试新类准确率变化  (pp)','New test accuracy  (pp)'))])
else:
    panels.extend([('fit_reduction_pct',tr('支持集响应误差降幅  (%)','Support error reduction  (%)')),
                   ('angle_deg',tr('实际权重写入夹角  (°)','Weight-step angle  (°)'))])
fig,axs=plt.subplots(1,len(panels),figsize=(15.8 if paired else 13.8,7.45),sharey=True)
fig.subplots_adjust(left=.115,right=.978,top=.755,bottom=.15,wspace=.17)
fig.text(.025,.936,tr('输入加权等谱的配对检验','Paired tests of input-weighted equal-spectrum steps'),fontsize=21,weight='bold')
fig.text(.026,.874,tr('ImageNet-R   /   3 个种子，9 个任务起点   /   相对原等谱 E，正值表示误差下降或准确率提高',
                     'ImageNet-R   /   3 seeds, 9 starts   /   Against original E. Positive changes favor the candidate.'),fontsize=12,color='#456172')
fig.legend([Line2D([],[],color=c,marker=m,linestyle='None',markersize=8) for _,c,m,_ in arms],
           [f'{a}   {n}' for a,_,_,n in arms],loc='upper right',bbox_to_anchor=(.985,.985),frameon=False,ncol=3,handletextpad=.3,columnspacing=1)
for ax,(field,title) in zip(axs,panels):
    ax.set_title(title,pad=14,fontsize=12.5,weight='bold')
    ax.axhspan(-1.36,.02,color='#eaf4f5',zorder=-1)
    for h in (7.25,3.75,.10):
        ax.axhline(h,lw=.7,color='#dbe2e6')
    ax.axvline(0,color='#84929c',lw=1.05)
    ax.grid(axis='x',alpha=.24,color='#87a1ae',lw=.7)
    ax.set_axisbelow(True)
    for j,(a,c,m,label) in enumerate(arms):
        if field in ('val_reduction_pct','fit_reduction_pct','angle_deg'):
            vals=[float(sh[s,t,a][field]) for s,t in keys]
        else:
            def accuracy(r):
                return 100*int(r[field+'_hits'])/int(r[field+'_n'])
            vals=[accuracy(main[s,t,a])-accuracy(main[s,t,'E']) for s,t in keys]
        vals=np.array(vals+[np.mean(vals)])
        place=y+.205*(1-j)
        ax.scatter(vals,place,s=[36]*9+[64],marker=m,color=c,ec='white',lw=.55,zorder=3)
    ax.margins(x=.1)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
    ax.set_ylim(-1.36,10.67)
    ax.set_yticks(y,[f'seed {s}   ·   T{t}' for s,t in keys]+[tr('九点均值','Mean')])
    ax.tick_params(axis='both',length=0,pad=8)
    for spine in ('left','top','right'):
        ax.spines[spine].set_visible(False)
axs[0].get_yticklabels()[-1].set_weight('bold')
if paired:
    foot=tr('第一列固定同一批 AdamW 提议。其余三列分别实际训练一轮、按支持集重建统计头，在全部已见类中预测。各列横轴尺度不同。',
            'First column uses the same proposals. Other columns use actual one-round forks with rebuilt heads and all seen candidates. Scales differ.')
else:
    foot=tr('四个方向都在同一批真实提议上计算，仅 E 写入权重。角度只度量可改变的空间。','Only E is written. Angles measure the size of the intervention.')
fig.text(.026,.045,foot,fontsize=11,color='#456172')
fig.savefig(root/'EVIDENCE.png',dpi=175,facecolor='white')
