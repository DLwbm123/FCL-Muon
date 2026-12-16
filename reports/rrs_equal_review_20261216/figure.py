"""Draw the two continuous contrasts from STAGES.csv with Matplotlib and a CJK font."""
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


def set_font():
    font_file = Path(os.environ.get("CJK_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc"))
    if font_file.is_file():
        font_manager.fontManager.addfont(str(font_file))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_file)).get_name()
    else:
        found = {f.name for f in font_manager.fontManager.ttflist}
        plt.rcParams["font.family"] = next(s for s in ("Noto Sans CJK SC", "Source Han Sans SC",
                                                      "Microsoft YaHei", "SimHei") if s in found)


def draw():
    here = Path(__file__).resolve().parent
    set_font()
    plt.rcParams["axes.unicode_minus"] = False
    with (here / "STAGES.csv").open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["condition"] == "rrs"]
    ink, muted, old, new = "#102D46", "#476174", "#1A9282", "#DB7839"
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.85), facecolor="white")
    fig.subplots_adjust(left=.065, bottom=.235, top=.703, right=.98, wspace=.16)
    fig.text(.038, .925, "等谱的收益出现在后期，回归聚合则在后期失分", color=ink, size=21, weight="bold")
    fig.text(.04, .861, "ImageNet-R    /    α = 0.05    /    三种子均值    /    全已见准确率变化（百分点）",
             size=11, color=muted)
    fig.legend(handles=[Patch(color=old, label="旧类贡献"), Patch(color=new, label="新类贡献"),
                        Line2D([0], [0], color=ink, lw=2, marker="o", markersize=5, label="合计")],
               loc="upper right", bbox_to_anchor=(.981, .919), ncol=3, columnspacing=1.3,
               fontsize=10.5, handlelength=1.35, frameon=False, labelcolor=ink)
    comparisons = [("equal", "A    固定 RRS 与 FedAvg，等谱减 AdamW"),
                   ("W", "B    固定 RRS 与等谱，普通回归减 FedAvg")]
    for ax, (arm, title) in zip(axes, comparisons):
        ax.set_title(title, loc="left", size=13.8, pad=15, color=ink, weight="bold")
        t = list(range(2, 11))
        def column(key):
            return [mean(float(r[key]) for r in rows if r["candidate"] == arm
                         and int(r["stage"]) == s) for s in t]
        overall = column("all_pp")
        ax.set_ylim(-1.8, 1.35)
        ax.set_xlim(1.47, 10.63)
        ax.axvspan(4.5, 10.63, color="#f1f6fa", zorder=0)
        ax.axhline(0, lw=1, color=muted, zorder=2)
        ax.set_yticks([-1.5, -1, -.5, 0, .5, 1])
        ax.set_xticks(t, [f"T{s}" for s in t])
        ax.tick_params(axis="both", labelsize=10, length=0, pad=6, labelcolor=muted)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="y", color="#d8e3eb", lw=.8, zorder=0)
        ax.set_axisbelow(True)
        for key, color, off in (("old_contribution_pp", old, -.15), ("new_contribution_pp", new, .15)):
            ax.bar([s+off for s in t], column(key), width=.28, color=color, zorder=3)
        ax.plot(t, overall, color=ink, marker="o", lw=2, markersize=5.8,
                markeredgecolor="white", markeredgewidth=.85, zorder=4)
        for xpos, label, vals in ((0., "T2–T4", overall[:3]), (.329, "T5–T10", overall[3:]),
                                  (.681, "T2–T10", overall)):
            ax.text(xpos, -.207, f"{label}   {mean(vals):+.3f}", transform=ax.transAxes,
                    fontsize=11.6, color=ink, weight="bold" if xpos > .6 else "normal")
    fig.text(.041, .047, "每期组别贡献 = 该组净增命中数 ÷ 当期全部测试样本数 × 100。折线为两组贡献之和，浅色背景标出 T5–T10。",
             size=10.5, color=muted)
    fig.savefig(here / "TRADEOFF.png", dpi=172)
    plt.close(fig)


if __name__ == "__main__":
    draw()
