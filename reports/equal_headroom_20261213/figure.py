"""Render the paired, seed-averaged diagnostic using only the public tables."""
from html import escape
from math import ceil, floor
from statistics import mean

from summarize import ROOT, read, primary, key

ink, muted = '#162e43', '#516879'
teal, red, blue = '#067568', '#b9471b', '#285bad'
rows = [r for r in read(ROOT/'CURVES.csv') if r['seed'] == 'mean']
points = [r for r in read(ROOT/'PER_STAGE.csv') if primary(key(r))]
assert [int(r['stage']) for r in rows] == list(range(1, 11))

def series(f):
    return [float(r[f]) for r in rows]

def contrib(group):
    out = []
    for t in range(1, 11):
        rs = [r for r in points if int(r['stage']) == t and r['cell'] == 'joint']
        assert len(rs) == 3
        out.append(mean(100*(int(r[group+'_gain']) - int(r[group+'_loss']))/int(r['samples']) for r in rs))
    return out

joint, center, scatter = map(series, ['joint_pp', 'center_pp', 'scatter_pp'])
old, new = contrib('old'), contrib('new')
assert all(abs(o + n - j) < 1e-9 for o, n, j in zip(old, new, joint))
v = joint + center + scatter + old + new
lo, hi = floor(2*(min(v)-.04))/2, ceil(2*(max(v)+.04))/2
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="510" viewBox="0 0 1160 510">',
       '<title>ImageNet-R 原等谱历史统计重算与新旧类贡献</title>',
       '<rect width="1160" height="510" fill="#fff"/>',
       '<g font-family="PingFang SC,Microsoft YaHei,Noto Sans CJK SC,Arial,sans-serif">']

def label(x, y, s, size=15, color=ink, bold=400, align='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{bold}" '
               f'text-anchor="{align}">{escape(str(s))}</text>')

def line(x, y, x1, y1, color, w=1):
    svg.append(f'<line x1="{x}" x2="{x1}" y1="{y}" y2="{y1}" stroke="{color}" stroke-width="{w}"/>')

def rect(x, y, w, h, c):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="1.5"/>')

def sy(value):
    return 407 - (value-lo)*224/(hi-lo)

def legend(x, y, color, name):
    rect(x, y-11, 16, 10, color)
    label(x+23, y, name, 15, muted)

label(36, 41, '旧类统计重算后，全类别准确率变化多少？', 25, ink, 700)
label(37, 73, 'ImageNet-R   /   原等谱 + LDA   /   α = 0.05   /   10 客户端全参与   /   三个种子等权平均', 16, muted)
label(1122, 43, f'{mean(joint):+.3f} pp', 26, teal, 700, 'end')
label(1122, 72, '联合重算的十阶段 AIA 变化', 15, muted, 400, 'end')
line(36, 94, 1124, 94, '#d7e1e8')
for panel, left in enumerate((81, 650)):
    label(left-45, 126, ('A   各项重算相对原统计的变化', 'B   联合重算的净变化来自哪些样本')[panel], 18, ink, 700)
    for offset, (col, name) in enumerate((
        [(teal, '中心与散布'), (blue, '只换中心'), (red, '只换散布')],
        [(blue, '旧类贡献'), (red, '新类贡献'), (teal, '合计')])[panel]):
        legend(left+offset*141, 157, col, name)
    for q in range(round(2*lo), round(2*hi)+1):
        tick = q/2
        y = sy(tick)
        line(left-14, y, left+462, y, '#9cabb5' if q == 0 else '#e6ebef', 1.3 if q == 0 else 1)
        label(left-23, y+5, f'{tick:+.1f}' if q else '0', 14, muted, 400, 'end')
    for i in range(10):
        x = left+49*i
        label(x, 434, 'T'+str(i+1), 14, muted, 400, 'middle')
        if panel:
            for offset, value, color in ((-14, old[i], blue), (1, new[i], red)):
                rect(x+offset, min(sy(0), sy(value)), 13, abs(sy(value)-sy(0)), color)
    curves = [(joint, teal)] if panel else [(scatter, red), (center, blue), (joint, teal)]
    for vals, color in curves:
        pts = ' '.join(f'{left+i*49},{sy(v)}' for i, v in enumerate(vals))
        width = 3 if color == teal else 2
        svg.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="{width}" '
                   'stroke-linecap="round" stroke-linejoin="round" fill="none"/>')
        for i, y in enumerate(vals):
            svg.append(f'<circle cx="{left+i*49}" cy="{sy(y)}" r="{width+1.3}" '
                       f'fill="{color}" stroke="white" stroke-width="1"/>')
label(37, 467, '纵轴为百分点。右图将各组净增命中数除以当期全部测试样本数，旧类与新类贡献相加得到联合重算的变化。', 15, muted)
label(37, 491, '重算使用历史训练图像和当前编码器，保留原 rank64 散布编码。结果仅用于离线诊断。', 15, muted)
svg.append('</g></svg>')
(ROOT/'HISTORY.svg').write_text('\n'.join(svg)+'\n', encoding='utf8')
