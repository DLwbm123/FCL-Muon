"""Recreate the static paired figure with Matplotlib from the published contrasts."""
import csv
from pathlib import Path
from statistics import fmean
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
COLORS = {2: '#2261A0', 5: '#C55A1A', 10: '#137A69'}
INK = '#172934'
SOFT = '#526675'
GROUPS = (('v_acc', 'New classes  ·  validation'),
          ('new_acc', 'New classes  ·  test'),
          ('old_acc', 'Old classes  ·  test'))
CASES = (('low_direction', 'At original FedAvg norm', 5.0),
         ('high_direction', 'At original regression norm', 4.0),
         ('fed_length', 'Along FedAvg', 2.5),
         ('reg_length', 'Along regression', 1.5),
         ('total', 'Regression minus FedAvg', 0))


def plot():
    with (ROOT/'CONTRASTS.csv').open(newline='') as f:
        obs = {(r['metric'], int(r['seed']), int(r['stage'])): r
               for r in csv.DictReader(f) if r['panel'] == 'all' and r['metric'] in dict(GROUPS)}
    assert len(obs) == 18
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'text.color': INK, 'xtick.color': SOFT, 'axes.labelcolor': SOFT})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.85))
    fig.subplots_adjust(left=.217, bottom=.14, top=.795, right=.952, wspace=.33)
    fig.text(.02, .94, 'How direction and update norm change accuracy', size=16.5, weight='bold')
    fig.text(.02, .884, 'ImageNet-R   /   One round   /   Percentage-point changes within each start',
             size=10.4, color=SOFT)
    handles = [Line2D([], [], marker='o', color=c, label=f'T{t}', lw=0, ms=7) for t, c in COLORS.items()]
    handles += [Line2D([], [], marker=m, color=SOFT, label=f'Seed {i}', lw=0, ms=6)
                for i, m in enumerate(('o', 's'))]
    handles.append(Line2D([], [], marker='|', lw=0, color=INK, label='Mean', mew=2.5, ms=11))
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.994, .973),
               frameon=False, handletextpad=.3, columnspacing=1.0, handlelength=1, ncol=6, fontsize=9.8)
    extent = max(abs(float(row[key])) for row in obs.values() for key, _, _ in CASES)
    lim = max(.1, 1.075*extent)
    for i, (ax, (metric, title)) in enumerate(zip(axes, GROUPS)):
        series = {key: {(s, t): float(obs[metric, s, t][key]) for t in COLORS for s in (0, 1)}
                  for key, _, _ in CASES}
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-.52, 5.76)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], symmetric=True))
        ax.grid(axis='x', color='#E3E9EE', lw=.7)
        ax.axvline(0, color='#9BAFBD', lw=1.0, zorder=1)
        for y in (3.45, .95):
            ax.axhline(y, color='#DFE6EB', lw=.8, zorder=0)
        ax.set_title(title, fontsize=11.8, fontweight='bold', pad=13, color=INK)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis='x', length=0, labelsize=9, pad=5)
        if i == 0:
            for h, top in [('1    Change direction', 5.59), ('2    Increase norm', 3.08),
                           ('3    Original updates', .58)]:
                ax.text(-.935, top, h, va='center', fontsize=10.5, weight='bold',
                        transform=ax.get_yaxis_transform())
        for key, name, y in CASES:
            if i == 0:
                ax.text(-.86, y, name, fontsize=10, color=SOFT, va='center', transform=ax.get_yaxis_transform())
            vals = series[key]
            mu = fmean(vals.values())
            for (seed, task), value in vals.items():
                offset = {2: .29, 5: 0, 10: -.29}[task] + (.072 if seed == 0 else -.072)
                ax.scatter(value, y+offset, color=COLORS[task], marker='os'[seed], alpha=.86,
                           s=26, zorder=3, edgecolors='none')
            ax.vlines(mu, y-.42, y+.42, color=INK, lw=2, zorder=2)
            ax.text(1.022, y, f'{mu:+.2f}', va='center', fontsize=9.8, weight='bold',
                    transform=ax.get_yaxis_transform())
    fig.text(.02, .028, 'Direction = regression minus FedAvg at the same norm.    '
             'Norm = large minus small in the same direction.    '
             'The right-hand labels are six-start means.', fontsize=9.5, color=SOFT)
    fig.savefig(ROOT/'PAIRED.png', dpi=170, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
