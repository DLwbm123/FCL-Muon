"""Static scientific figures from PER_STAGE, FRONTIER, TARGETS and SENSITIVITY. No model access."""
from collections import defaultdict
import csv
import os
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

BASE = Path(__file__).resolve().parent
D = "#ad541e"
E = "#007d73"
INK = "#14344b"
MUTED = "#486376"
GRID = "#d4e1e8"
SHADE = "#eff5f8"
CELL = {"actual": "实际递推", "center": "仅重算旧中心"}
C = {"equal": E, "adamw": D}
NAME = {"equal": "等谱", "adamw": "AdamW"}
STAGES = range(2, 11)


def fonts():
    p = Path(os.environ.get("CJK_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc"))
    if p.is_file():
        font_manager.fontManager.addfont(str(p))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(p)).get_name()
    else:
        installed = {f.name for f in font_manager.fontManager.ttflist}
        plt.rcParams["font.family"] = next(n for n in ["Noto Sans CJK SC", "Source Han Sans SC",
                                                       "Microsoft YaHei", "SimHei"] if n in installed)
    plt.rcParams.update({"axes.unicode_minus":False, "xtick.color":MUTED, "ytick.color":MUTED,
                         "text.color":INK, "axes.labelcolor":INK, "axes.titlecolor":INK})


def table(stem):
    with (BASE/(stem+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def heading(fig, main, sub):
    fig.text(.035,.943,main,fontsize=18,weight="bold",va="center")
    fig.text(.036,.89,sub,fontsize=11,color=MUTED,va="center")


def save(fig, name):
    fig.savefig(BASE/(name+".png"), dpi=165, facecolor="white")
    plt.close(fig)


def gains(points):
    fig, axs = plt.subplots(2,1,figsize=(12.8,8.35))
    fig.subplots_adjust(left=.174,right=.974,top=.788,bottom=.114,hspace=.39)
    heading(fig,"每期不损失任何旧类命中时，新类最多能多对几次？",
            "ImageNet-R    /    单元格为新类净增命中次数    /    每条轨迹都以自己的零偏移成绩为起点")
    scale = max(1, max(int(row["recovered"]) for row in points.values()))
    for ax, cell in zip(axs, CELL):
        groups = [(s,a) for a in C for s in range(3)]
        yy = np.arange(6)
        for j,(s,a) in enumerate(groups):
            vals = [int(points[s,t,a,cell]["recovered"]) for t in STAGES]
            cmap = LinearSegmentedColormap.from_list("g",["#f1f5f7",C[a]])
            for t,v in zip(STAGES, vals):
                ax.add_patch(plt.Rectangle((t-.48, j-.46),.96,.92,fc=cmap(v/scale),ec="none"))
                color = "white" if v/scale > .68 else INK if v else "#60778a"
                ax.text(t,j,str(v),color=color,fontsize=12,ha="center",va="center")
        ax.set(xlim=(1.5,10.5),ylim=(5.5,-.5))
        ax.set_xticks(list(STAGES),[f"T{t}" for t in STAGES])
        ax.set_yticks(yy,[f"{NAME[a]}   ·   seed {s}" for s,a in groups])
        for label,(_,a) in zip(ax.get_yticklabels(),groups):
            label.set_color(C[a])
        ax.tick_params(labelsize=10.6,length=0,pad=7)
        ax.axhline(2.5,color=MUTED,lw=1)
        ax.axvline(9.5,color=INK,lw=1)
        ax.axvline(4.5,color=INK,lw=1)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(CELL[cell],loc="left",pad=10,fontsize=13.5,weight="bold")
        fields = []
        for a in C:
            nums = []
            for window in [range(5,10),[10]]:
                block = [points[s,t,a,cell] for t in window for s in range(3)]
                nums.append(f"+{mean(float(k['gain_pp']) for k in block):.3f}")
            fields.append(f"{NAME[a]}   {nums[0]}  /  {nums[1]}")
        ax.text(1,1.054,"T5–T9 / T10（pp）     "+"       ".join(fields),ha="right",
                va="bottom",fontsize=10.4,transform=ax.transAxes,color=MUTED)
    fig.text(.036,.035,"竖线分开 T2–T4、T5–T9 和 T10。每期可独立选偏移，结果为测试标签下的事后上限。",color=MUTED,fontsize=10.5)
    save(fig,"ZERO_LOSS")


def matched():
    targets = table("TARGETS")
    fig, axes = plt.subplots(2,1,figsize=(12.8,8.4))
    fig.subplots_adjust(left=.086,right=.965,top=.773,bottom=.133,hspace=.48)
    heading(fig, "旧类命中完全相同时，两组可达到的新类准确率差",
            "等谱减 AdamW，单位为百分点    /    正值表示等谱较高    /    大点为可比种子均值，小点为各个种子")
    paint = {"actual":"#1e5592", "center":"#9b487f"}
    legend=[Line2D([],[],color=paint[c],marker="os"[i],markersize=7,ls="none",label=CELL[c])
            for i,c in enumerate(CELL)]
    fig.legend(handles=legend,loc="upper right",bbox_to_anchor=(.976,.921),
               frameon=False,ncol=2,handletextpad=.25,fontsize=11)
    relevant = [r for r in targets if r["target"] in ("low", "high") and int(r["valid"])]
    for ax,target,title in zip(axes, ("low","high"), ("A   旧类命中对齐到双方原始值的较低者",
                                                       "B   旧类命中对齐到较高者，双方均不损失旧类")):
        ax.axvspan(4.5,9.5,color=SHADE,zorder=0)
        ax.axhline(0,color=INK,lw=1,zorder=1)
        vals = [0.] + [float(r["new_gap_pp"]) for r in relevant if r["target"] == target]
        margin = .12*max(1.,max(vals)-min(vals))
        bottom, top = min(vals)-margin, max(vals)+1.9*margin
        ax.set(xlim=(1.45,10.55),ylim=(bottom,top))
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="y",color=GRID,lw=.7)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(length=0,pad=5,labelsize=10.4)
        ax.set_xticks(list(STAGES),[f"T{i}" for i in STAGES])
        ax.set_title(title,loc="left",pad=12,size=12.6,weight="bold")
        for i,c in enumerate(CELL):
            for t in STAGES:
                x = t + (-.16 if not i else .16)
                pts = [(int(r["seed"]), float(r["new_gap_pp"])) for r in relevant
                       if r["cell"]==c and int(r["stage"])==t and r["target"]==target]
                if pts:
                    vals=[d for _,d in pts]
                    ax.vlines(x,min(vals),max(vals),color=paint[c],lw=1.1,alpha=.38,zorder=2)
                    for s,v in pts:
                        ax.scatter([x+.045*(s-1)], [v], s=21, marker="os"[i], color=paint[c],alpha=.52,zorder=3)
                    ax.scatter([x],[mean(vals)],s=70,color=paint[c],edgecolors="white",lw=.65,
                               marker="os"[i],zorder=4)
                if len(pts)<3:
                    ax.text(x,top-.2*margin,f"{len(pts)}/3",fontsize=9,ha="center",va="top",color=paint[c])
    fig.text(.036,.033,"标注为可比的种子数，未标注处为 3/3。A、B 纵轴各自缩放，只比较双方都能达到的整数命中。浅色底为 T5–T9。",
             color=MUTED,fontsize=10.5)
    save(fig,"MATCHED")


def sensitivity():
    """At a fixed old count for all four curves, isolate each arm's movement."""
    rows = {(r["window"],r["seed"]):r for r in table("SENSITIVITY")}
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.65),sharey=True)
    fig.subplots_adjust(left=.087,right=.972,top=.716,bottom=.19,wspace=.075)
    fig.text(.035,.925,"四条曲线对齐旧类命中后，重算旧中心使新类准确率改变多少？",
             fontsize=17,weight="bold",va="center")
    fig.text(.036,.835,"重算减实际，单位为百分点    /    各期固定目标为两组、两种读出的最低原始旧类命中",
             color=MUTED,fontsize=10.7,va="center")
    fig.legend(handles=[Patch(facecolor=C[a],label=NAME[a])for a in C],loc="upper right",
               bbox_to_anchor=(.979,.885),ncol=2,frameon=False,fontsize=11)
    ticks=np.arange(4)
    keys = ("0","1","2","all")
    vals = [float(r["center_minus_actual_"+a+"_pct"]) for (w,s),r in rows.items()
            if w in ("T5-T9","T10") for a in C]
    bottom = min(0,min(vals))-.93
    top = max(0,max(vals))+.9
    for w,ax in zip(("T5-T9","T10"), axes):
        ax.axvspan(2.53,3.47,facecolor=SHADE)
        ax.axhline(y=0,color=INK,lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=GRID,lw=.65)
        ax.tick_params(axis="both",length=0,pad=7,labelsize=10.3)
        ax.set_xticks(ticks,["seed 0","seed 1","seed 2","三种子均值"])
        ax.set_xlim(-.48,3.48)
        ax.set_ylim(bottom,top)
        for i,a in enumerate(C):
            yy = [float(rows[w,s]["center_minus_actual_"+a+"_pct"]) for s in keys]
            xx = ticks + (-.188 if i==0 else .188)
            ax.bar(xx,yy,width=.32,fc=C[a],zorder=2)
            for x,y in zip(xx,yy):
                ax.text(x,y+(.113 if y>=0 else -.113),f"{y:+.2f}",color=C[a],size=9.9,
                        va="bottom" if y>=0 else "top",ha="center")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(w.replace("-","–"),loc="left",pad=9,fontsize=13.3)
    fig.text(.035,.052,"每个种子、阶段的旧类目标独立固定。两种读出都重新寻找该目标上的最佳新类命中，偏移由测试标签事后选取。",
             color=MUTED,fontsize=10.4)
    save(fig,"FIXED_OLD")


def branches(points):
    groups = defaultdict(list)
    for r in table("FRONTIER"):
        groups[int(r["seed"]), int(r["stage"]), r["arm"], r["cell"]].append(
            tuple(int(r[k]) for k in ("old_first", "old_last", "best_new")))
    for s in range(3):
        for c in CELL:
            fig, axes = plt.subplots(3,3,figsize=(14,10.65))
            fig.subplots_adjust(left=.074,right=.978,top=.816,bottom=.118,wspace=.24,hspace=.48)
            heading(fig, f"同一旧类准确率下的新类上限    ·    {CELL[c]}    ·    seed {s}",
                    "ImageNet-R    /    横轴为旧类准确率，纵轴为新类准确率（%）    /    放大两组原始旧类命中附近的范围")
            legend = [Line2D([], [], color=C[a], lw=2,ls="-" if a=="equal" else "--",label=NAME[a]) for a in C]
            legend += [Line2D([], [], ls="none", color=INK, marker="o",mfc="white",label="原始点"),
                       Line2D([], [], ls="none", color=INK, marker="D",label="旧类零损失时的新类最高点"),
                       Patch(color="#dfedf4", label="两种原始旧类率之间")]
            fig.legend(handles=legend,loc="center",bbox_to_anchor=(.485,.851),ncol=5,frameon=False,fontsize=10.6)
            for t,ax in zip(STAGES,axes.flat):
                e,d=[points[s,t,a,c] for a in C]
                o,n=int(e["old_n"]),int(e["new_n"])
                limits=sorted([int(r["zero_old"]) for r in (e,d)])
                maxq=max(int(r["old_ceiling"]) for r in (e,d))
                width=max(limits[1]-limits[0],int(o*.01),10)
                left=max(0,limits[0]-max(3,int(.42*width)))
                right=min(maxq,limits[1]+max(3,int(.42*width)))
                ax.axvspan(limits[0]*100/o,limits[1]*100/o,fc="#dfedf4",alpha=.78,zorder=0)
                for a,r in zip(C,(e,d)):
                    xx,yy=[],[]
                    for lo,hi,y in groups[s,t,a,c]:
                        if lo>right or hi<left:
                            continue
                        for q in range(max(lo,left),min(hi,right)+1):
                            if xx and q > xx[-1]+1:
                                xx.append(np.nan)
                                yy.append(np.nan)
                            xx.append(q)
                            yy.append(y)
                    ax.step(100*np.asarray(xx)/o,100*np.asarray(yy)/n,where="mid",lw=1.45,
                            color=C[a],ls="-" if a=="equal" else "--",marker=".",ms=2)
                    x=100*int(r["zero_old"])/o
                    ax.scatter(x,100*int(r["zero_new"])/n,s=52,facecolor="white",edgecolor=C[a],
                               marker="o",lw=1.6,zorder=5)
                    ax.scatter(x,100*int(r["protected_new"])/n,s=20,color=C[a],marker="D",lw=0,zorder=6)
                ax.set_title(f"T{t}   ·   旧类 {o}   /   新类 {n}",fontsize=10.8,loc="left",pad=8)
                ax.set_xlim(100*(left-.45)/o,100*(right+.45)/o)
                ax.margins(y=.17)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.grid(color=GRID,lw=.6)
                ax.set_axisbelow(True)
                ax.tick_params(length=0,pad=4,labelsize=9)
                for spine in ax.spines.values():
                    spine.set_visible(False)
            fig.supylabel("新类准确率（%）",x=.017,y=.47,size=11.5)
            fig.supxlabel("旧类准确率（%）",y=.059,size=11.5)
            fig.text(.04,.022,"每个点都可由一个统一偏移达到。曲线按整数命中显示，跳过不可达的命中数。小图的坐标范围各自缩放，完整数据见 FRONTIER.csv。",
                     size=10.3,color=MUTED)
            save(fig, f"CURVE_{c}_{s}")


if __name__ == "__main__":
    fonts()
    pts = {(int(r["seed"]),int(r["stage"]),r["arm"],r["cell"]):r for r in table("PER_STAGE")}
    gains(pts)
    matched()
    sensitivity()
    branches(pts)
