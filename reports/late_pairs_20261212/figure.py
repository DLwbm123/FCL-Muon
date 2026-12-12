"""Draw paired accuracy differences on a common scale, using only observed stages."""
import argparse
import csv
from html import escape
from math import ceil,floor
from pathlib import Path
from statistics import mean

CONDITIONS = [('original','原协议存档 · α=0.05'), ('alpha','较均匀的划分 · α=0.5'),
              ('partial','每任务固定 8/10 客户端'), ('order','更换任务顺序')]
INK,GRAY,OLD,NEW,LINE='#162a41','#4b6174','#138176','#d47430','#203f6c'
BASE=Path(__file__).resolve().parent


def draw(folder):
    with (folder/'PAIRED.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['condition']!='cifar' and int(r['stage'])>1]
    values=[float(r[k]) for k in ('all_pp','old_contribution_pp','new_contribution_pp') for r in rows]
    hi=max(1.5,ceil((max(values)+.04)*2)/2)
    lo=min(-.5,floor((min(values)-.01)*2)/2)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="846" viewBox="0 0 1200 846" role="img" aria-labelledby="t d">',
         '<title id="t">ImageNet-R 等谱减 AdamW 的逐阶段差值</title>',
         '<desc id="d">条形表示新旧类各自对总体准确率差的贡献，折线为其和，四个面板共用刻度。</desc>',
         '<rect width="1200" height="846" fill="white"/>',
         '<g font-family="system-ui, PingFang SC, Microsoft YaHei, sans-serif">']
    def label(x,y,s,size=15,color=GRAY,bold=400,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}" font-weight="{bold}">{escape(s)}</text>')
    def line(x1,y1,x2,y2,c,sw):
        svg.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{c}" stroke-width="{sw}"/>')
    def dot(x,y):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="{LINE}" stroke="white" stroke-width="1.5"/>')
    label(40,47,'ImageNet-R  ·  等谱相对 AdamW 的逐阶段变化',26,INK,650)
    label(40,79,'seed 2    /    全部已见类别共同竞争    /    单位为百分点',16)
    for x,c,txt in [(700,OLD,'旧类贡献'),(848,NEW,'新类贡献')]:
        line(x,68,x,85,c,12)
        label(x+16,82,txt,16,INK)
    line(997,76,1031,76,LINE,3)
    dot(1014,76)
    label(1044,82,'总体差值',16,INK)
    for i,(key,title) in enumerate(CONDITIONS):
        g=[r for r in rows if r['condition']==key]
        assert g and [int(r['stage']) for r in g]==list(range(2,2+len(g)))
        x0=96+(i%2)*586
        y0=166+(i//2)*322
        def fy(v):
            return y0+215*(hi-v)/(hi-lo)
        label(x0-51,y0-27,title,18,INK,600)
        last=int(g[-1]['stage'])
        late=mean(float(r['all_pp']) for r in g if int(r['stage'])>=5)
        label(x0+480,y0-27,f'T5–T{last} 均值  {late:+.3f}',16,LINE,600,'end')
        for step in range(round(lo*2),round(hi*2)+1):
            y=fy(step/2)
            label(x0-13,y+5,'0' if step==0 else f'{step/2:+.1f}',13,GRAY,400,'end')
            line(x0,y,x0+480,y,'#8594a1' if step==0 else '#dfe6eb',1.5 if step==0 else 1)
        pts=[]
        for t in range(2,11):
            x=x0+26+(t-2)*53.5
            label(x,y0+241,f'T{t}',14,GRAY,400,'middle')
            if t>last:
                continue
            r=g[t-2]
            for c,k,offset in [(OLD,'old_contribution_pp',-8),(NEW,'new_contribution_pp',8)]:
                line(x+offset,fy(0),x+offset,fy(float(r[k])),c,13)
            pts.append((x,fy(float(r['all_pp']))))
        commands=' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
        svg.append(f'<polyline points="{commands}" stroke="white" stroke-width="5" fill="none"/>')
        svg.append(f'<polyline points="{commands}" stroke="{LINE}" stroke-width="2.8" fill="none"/>')
        for x,y in pts:
            dot(x,y)
    line(40,767,1160,767,'#cfd9e1',1)
    label(40,797,'旧类贡献 = 旧类净增命中数 ÷ 当阶段全部样本数 × 100， 新类同理。两项相加即总体差值。',16,INK)
    label(40,824,'T1 共用同一模型，未画出。每个面板仅比较同一条件下的配对结果，右上角为后期各阶段等权均值。',15)
    svg.append('</g></svg>')
    (folder/'LATE_PAIRS.svg').write_text('\n'.join(svg)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path,nargs='?',default=BASE)
    draw(p.parse_args().folder)
