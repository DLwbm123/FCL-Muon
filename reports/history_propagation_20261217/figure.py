"""Static figures from released CSVs. No access to original features or labels."""
from pathlib import Path
from statistics import mean
from math import sqrt
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from references import read

HERE=Path(__file__).resolve().parent
INK="#183448"
SUB="#496273"
COLD="#235986"
GREEN="#007467"
ORANGE="#ba521a"
PINK="#885387"
GRID="#dce6ea"
SHADE="#eff5f8"
LABELS={"rrs":"RRS","pca":"PCA"}
X=np.arange(2,11)
METHOD={"adamw":"固定 AdamW","equal":"等谱"}
MARKERS=(("delta_R",COLD,"o","实际递推 R"),("delta_S",ORANGE,"s","重置上期 S"),
         ("delta_J",GREEN,"^","本期重算 J"))


def fonts():
    p=Path(os.getenv('CJK_FONT','/System/Library/Fonts/Hiragino Sans GB.ttc'))
    if p.exists():
        font_manager.fontManager.addfont(str(p))
        family=font_manager.FontProperties(fname=str(p)).get_name()
    else:
        installed={f.name for f in font_manager.fontManager.ttflist}
        family=next(n for n in ['Noto Sans CJK SC','Source Han Sans SC','Microsoft YaHei','SimHei'] if n in installed)
    plt.rcParams.update({"font.family":family,"axes.unicode_minus":False,"text.color":INK,
                         "xtick.color":SUB,"ytick.color":SUB,"axes.titlecolor":INK,
                         "axes.labelcolor":INK,"font.size":10.8})


def finish(fig,name):
    fig.savefig(HERE/(name+'.png'),dpi=165,facecolor='white')
    plt.close(fig)


def title(fig,name,subtitle):
    fig.text(.036,.948,name,size=18,weight='bold',va='center')
    fig.text(.037,.888,subtitle,size=11,color=SUB,va='center')


def clean(ax,zero=True):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=GRID,lw=.75)
    if zero:
        ax.axhline(0,color=INK,lw=.9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0,pad=5)
    ax.yaxis.set_major_locator(MaxNLocator(5))


def key(fig,series,y=.832):
    handles=[Line2D([],[],marker=m,ms=6,color=c,label=n,lw=1.8)for _,c,m,n in series]
    fig.legend(handles=handles,ncol=len(handles),bbox_to_anchor=(.5,y),loc='center',frameon=False)


def table(file):
    return read(HERE/(file+'.csv'))


def annotate_bottom(fig,caption):
    fig.text(.037,.034,caption,size=10.4,color=SUB)


def primary():
    a={(r['basis'],r['seed']):r for r in table('DECOMPOSITION') if r['condition']=='default'
        and r['metric']=='all' and r['window']=='T2-10'}
    b={(r['basis'],int(r['stage']),r['metric']):r for r in table('PAIRED_STAGE')
        if r['condition']=='default'and r['seed']=='mean'}
    fig,axs=plt.subplots(2,2,figsize=(13.2,9.0),sharey='row')
    fig.subplots_adjust(top=.760,left=.083,right=.975,hspace=.435,wspace=.117,bottom=.113)
    title(fig,"重置上一阶段统计后，等谱相对固定 AdamW 还领先多少？",
          "ImageNet-R    /    α = 0.05，10 / 10 参与    /    差值单位为百分点，正值表示等谱更高")
    key(fig,MARKERS,.832)
    both=[float(a[k][f])for k in a for f,*_ in MARKERS]
    amin,amax=min(0.,*both),max(0.,*both)
    pad=.18*(amax-amin)
    for j,bas in enumerate(LABELS):
        ax=axs[0,j]
        clean(ax)
        ax.axvspan(2.54,3.46,color=SHADE,zorder=0)
        ax.set_title(LABELS[bas]+"   ·   T2–T10 全已见 AIA 差",loc='left',size=12.4,pad=12)
        ax.set_xticks(range(4),['seed 0','seed 1','seed 2','均值'])
        ax.set_xlim(-.49,3.49)
        ax.set_ylim(amin-pad,amax+pad)
        for i,(f,c,m,_) in enumerate(MARKERS):
            for x,s in enumerate(('0','1','2','mean')):
                xx=x+(i-1)*.289
                y=float(a[bas,s][f])
                ax.vlines(xx,0,y,color=c,lw=1.8)
                ax.scatter(xx,y,color=c,marker=m,s=51,zorder=5)
                ax.annotate(f'{y:+.2f}',(xx,y),xytext=(0,7 if y>=0 else -7),textcoords='offset points',
                            ha='center',va='bottom' if y>=0 else 'top',size=8.6,color=c)
        ax=axs[1,j]
        clean(ax)
        ax.set_title(LABELS[bas]+"   ·   各期全已见准确率差，三种子平均",loc='left',size=12.4,pad=12)
        ax.set_xticks(X,[f'T{t}' for t in X])
        ax.set_xlim(1.7,10.3)
        for i,(f,c,m,_)in enumerate(MARKERS):
            ax.plot(X,[float(b[bas,t,'all'][f])for t in X],lw=2.0 if not i else 1.55,color=c,
                    ls=['-','--','-.'][i],marker=m,ms=5)
        ax.margins(y=.14)
    annotate_bottom(fig,"每条轨迹只按原始状态递推。重置上期沿用本期映射，本期重算同时替换中心与散布。两种重算均需要历史训练图。")
    finish(fig,'READOUTS')


def history():
    b={(r['basis'],int(r['stage']),r['metric']):r for r in table('PAIRED_STAGE')
       if r['condition']=='default'and r['seed']=='mean'}
    g={(r['basis'],int(r['stage']),r['arm'],int(r['seed'])):r for r in table('GEOMETRY')if r['condition']=='default'}
    fig,axs=plt.subplots(2,2,figsize=(13.2,8.9),sharey='row')
    fig.subplots_adjust(top=.783,left=.083,right=.975,hspace=.56,wspace=.117,bottom=.115)
    title(fig,"历史状态对旧类与新类成绩的影响",
          "上图分解实际递推与重置上期之间的等谱相对优势差 H。下图比较旧中心传入误差与本期新增误差。")
    topkeys=[('old_contribution',COLD,'s','旧类对 H 的贡献'),('new_contribution',ORANGE,'s','新类对 H 的贡献'),('all',INK,'o','H 合计')]
    key(fig,topkeys,.835)
    max_rms=0
    for j,bas in enumerate(LABELS):
        ax=axs[0,j]
        clean(ax)
        ax.set_title(LABELS[bas]+"   ·   全已见准确率贡献（pp）",loc='left',size=12.1,pad=9)
        for i,(metric,c,m,label)in enumerate(topkeys):
            v=[float(b[bas,t,metric]['H'])for t in X]
            if i<2:
                ax.bar(X+(-.17 if i==0 else .17),v,width=.31,color=c)
            else:
                ax.plot(X,v,marker=m,lw=1.5,color=c,ms=5)
        ax.margins(y=.12)
        ax=axs[1,j]
        clean(ax,False)
        ax.set_title(LABELS[bas]+"   ·   旧中心误差均方根",loc='left',size=12.1,pad=10)
        for arm,c in [('equal',GREEN),('adamw',PINK)]:
            for suffix,ls,m in [('propagated','-','o'),('innovation','--','s')]:
                ys=[sqrt(mean(float(g[bas,t,arm,s]['mu_'+suffix])for s in range(3)))for t in X]
                max_rms=max(max_rms,*ys)
                ax.plot(X,ys,lw=1.8,color=c,marker=m,ms=4.8,ls=ls)
        for ax in axs[:,j]:
            ax.set_xticks(X,[f'T{t}'for t in X])
            ax.set_xlim(1.55,10.45)
    axs[1,0].set_ylim(0,1.105*max_rms)
    leg=[Line2D([],[],color=c,ls=ls,marker=m,lw=1.8,ms=5,label=METHOD[arm]+' '+nm)
         for arm,c in [('equal',GREEN),('adamw',PINK)]for ls,m,nm in [('-','o','传入'),('--','s','新增')]]
    fig.legend(handles=leg,ncol=4,loc='center',bbox_to_anchor=(.5,.473),frameon=False)
    annotate_bottom(fig,"分组贡献以全已见测试图像为分母。几何误差按旧类及种子等权求均方后开根号，不能将两个均方根直接相加。")
    finish(fig,'HISTORY')


if __name__=='__main__':
    fonts()
    primary()
    history()
