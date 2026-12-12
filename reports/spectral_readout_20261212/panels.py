"""Visualize recorded class-arrival cohorts and paired terminal statistics."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def rows(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def draw():
    from html import escape
    ink,muted,grid,teal,red='#112f46','#526876','#d5e0e6','#007f78','#b84b2b'
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="550" viewBox="0 0 1200 550" role="img" aria-labelledby="title description">',
           '<title id="title">T10 早期类别准确率及离线统计对照</title>',
           '<desc id="description">左侧为普通 Full 下按任务分解的准确率，右侧为固定角度读出时新训练与原等谱的准确率差。</desc>',
           '<rect width="1200" height="550" fill="white"/>',
           '<g font-family="system-ui, PingFang SC, Microsoft YaHei, sans-serif">']
    def text(x,y,s,size=14,color=muted,bold=400,anchor='start'):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>')
    def line(x,y,u,v,c,w=1):
        lines.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
    def dot(x,y,c,r=5):
        lines.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="white" stroke-width="1.5"/>')
    text(38,43,'哪些类别受损，重新估计统计量能补回多少？',26,ink,650)
    text(38,74,'ImageNet-R   /   seed 0   /   冻结 T10 编码器   /   全部 200 个类别共同竞争',16)
    line(38,96,1162,96,grid)
    text(38,131,'按类别首次出现的任务分组',19,ink,620)
    for i,(c,label) in enumerate(((teal,'原等谱'),(red,'新训练'))):
        x=43+i*114
        line(x,157,x+26,157,c,3)
        dot(x+13,157,c)
        text(x+35,162,label,15,ink)
    text(300,162,'原日志 Full · 准确率 %',14)
    data=rows('ARCHIVE_BY_TASK.csv')
    def xy(t,val):
        return (92+(t-1)*49,435-2.42*val)
    for tick in range(0,101,20):
        _,y=xy(1,tick)
        line(71,y,557,y,grid)
        text(59,y+4,str(tick),13,muted,400,'end')
    for task in range(1,11):
        text(xy(task,0)[0],461,f'T{task}',13,muted,400,'middle')
    for arm,c in (('equal',teal),('shared',red)):
        points=[xy(int(r['arrival']),float(r['all_seen_pct'])) for r in data
                if r['arm']==arm and r['stage']=='10' and r['branch']=='full']
        assert len(points)==10
        for (x,y),(u,v) in zip(points,points[1:]):
            line(x,y,u,v,c,3)
        for x,y in points:
            dot(x,y,c)
    line(592,118,592,468,grid)
    text(628,131,'同一角度读出下，改变统计来源',19,ink,620)
    text(628,162,'新训练减原等谱 · 百分点，越靠近 0 差距越小',15)
    endpoints=rows('ENDPOINT_SPLIT.csv')
    groups={r['arm']:r for r in endpoints if r['metric']=='all_pct' and r['head']=='angle'}
    for tick in (-9,-6,-3,0):
        x=1125+tick*35
        line(x,192,x,435,grid if tick else muted)
        text(x,461,str(tick),14,muted,400,'middle')
    for j,(name,key) in enumerate([('原统计','original'),('只重算散布','fresh_scatter'),
                                   ('只重算中心','fresh_centers'),('全部重算','both')]):
        diff=float(groups['shared'][key])-float(groups['equal'][key])
        y=221+j*61
        text(629,y+5,name,15,ink)
        x=1125+diff*35
        line(x,y,1125,y,red,14)
        text(x-10,y+5,f'{diff:.3f}',14,ink,600,'end')
    line(38,488,1162,488,grid)
    text(38,520,'两图采用不同的固定读出，各图内部做配对。重算历史统计使用旧训练图像，仅供离线诊断，不能作为无回放方法成绩。',15)
    lines.append('</g></svg>')
    (ROOT/'DIAGNOSIS.svg').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    draw()
