"""Plot measured trade-offs and the support of the pre-specified comparisons."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
INK = '#192d43'
MUTED = '#51657b'
GRID = '#e2e8f0'
BLUE = '#3266a0'
GREEN = '#00816c'
RED = '#b6492b'


def read(name):
    with (ROOT / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


def selected(data, seed, stage):
    return next((v for v in data if int(v['seed']) == seed and v['selected'] == '1'
                 and v['rule'] == 'adjacent' and v['stage'] == str(stage)), None)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=.7)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=9, colors=MUTED)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))


def figure():
    data, match, stages = read('SUMMARY'), read('MATCH'), read('MATCH_STAGE')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.labelcolor': MUTED,
                         'text.color': INK, 'font.size': 10})
    fig = plt.figure(figsize=(12, 7.3), facecolor='white')
    grid = fig.add_gridspec(2, 2, height_ratios=(1.85, 1), left=.085, right=.98, top=.775,
                            bottom=.14, wspace=.21, hspace=.72)
    fig.text(.044, .953, 'Does equalization preserve more old classes at the same new accuracy?',
             fontsize=16, fontweight='bold')
    fig.text(.044, .906, 'ImageNet-R   /   all seen classes   /   complete pairs only (seeds 0 and 2)   /   means from T2 to T10',
             color=MUTED, fontsize=11)
    legend = [Line2D([], [], color=BLUE, marker='o', label='AdamW, adapter LR multiplier'),
              Line2D([], [], color=GREEN, marker='D', ls='', label='Equal spectrum'),
              Line2D([], [], color=INK, marker='o', mfc='white', ls='', label='Matched reference')]
    fig.legend(handles=legend, loc='center left', bbox_to_anchor=(.034, .854), ncol=3, frameon=False)
    differences = []
    for col, seed in enumerate((0,2)):
        ax = fig.add_subplot(grid[0, col])
        style(ax)
        r = {x['arm']: x for x in data if int(x['seed']) == seed}
        x, y = np.array([[float(r[a][k]) for a in ('half', 'three_quarters', 'adamw', 'equal')]
                         for k in ('new', 'old')])
        ax.plot(x[:3], y[:3], '-o', color=BLUE, lw=1.7, markersize=6)
        ax.scatter(x[3], y[3], s=65, marker='D', color=GREEN, edgecolor='white', zorder=5)
        dx, dy = max(np.ptp(x), .4), max(np.ptp(y), .2)
        ax.set(xlim=(min(x)-dx*.17, max(x)+dx*.17), ylim=(min(y)-dy*.28, max(y)+dy*.29))
        for j, tag in enumerate(('0.5×', '0.75×', '1.0×')):
            ax.annotate(tag, (x[j], y[j]), xytext=(0, -16 if j == 1 else 9),
                        textcoords='offset points', ha='center', fontsize=9, color=BLUE)
        m = selected(match, seed, 'T2-T10')
        note, color = 'Outside observed range', MUTED
        if m:
            gap = float(m['d_old'])
            ref = float(m['ref_old'])
            color = GREEN if gap > 0 else RED
            note = f'{gap:+.3f} pp'
            ax.plot([x[3], x[3]], [y[3], ref], '--', lw=1.8, color=color)
            ax.scatter(x[3], ref, s=46, ec=INK, fc='white', zorder=4)
        ax.text(0, 1.04, f'Seed {seed}', transform=ax.transAxes, fontweight='bold', fontsize=11)
        ax.text(1, 1.04, note, transform=ax.transAxes, color=color, ha='right', fontweight='bold')
        if seed == 0:
            ax.set_ylabel('Old accuracy (%)', labelpad=7)
        ax.set_xlabel('New accuracy (%)', labelpad=6)
        changes = []
        for t in range(2, 11):
            u = selected(stages, seed, t)
            changes.append(float(u['d_old']) if u else np.nan)
        differences.append(changes)
    ax = fig.add_subplot(grid[1, :])
    matrix = np.array(differences)
    maxabs = max(.1, np.nanmax(np.abs(matrix)))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('signed', ['#d57356', '#f7f9fb', '#24a78a'])
    cmap.set_bad('#e8edf3')
    ax.imshow(matrix, vmin=-maxabs, vmax=maxabs, cmap=cmap, aspect='auto')
    ax.set_title('Separate match at each stage   /   old accuracy difference (pp)', loc='left',
                 fontweight='bold', fontsize=11, pad=10)
    ax.set_xticks(range(9), [f'T{t}' for t in range(2, 11)])
    ax.set_yticks(range(2), ['Seed 0','Seed 2'])
    ax.tick_params(length=0, pad=7)
    for s in ax.spines.values():
        s.set_visible(False)
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(j, i, f'{v:+.2f}' if np.isfinite(v) else '—', ha='center', va='center', fontsize=10)
    for x in np.arange(.5, 9):
        ax.axvline(x, color='white', lw=2)
    for y in (.5,):
        ax.axhline(y, color='white', lw=2)
    fig.text(.044, .043, 'Top panels match mean new accuracy per seed. Bottom cells match each stage separately. '
             'Dashes mark no overlap. Lines interpolate measured scores.', fontsize=9, color=MUTED)
    fig.savefig(ROOT / 'EVIDENCE.png', dpi=185, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    figure()
