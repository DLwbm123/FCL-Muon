"""Render side-by-side 2x2 donor means and per-seed marginal effects as standalone SVG."""
from pathlib import Path
from html import escape
import csv

BASE=Path(__file__).resolve().parent
INK='#122c3d'
FAINT='#465e70'
BG='#f3f6f7'
RULE='#d7e1e6'
TEAL='#08675f'
RUST='#98411f'
WHITE='#ffffff'


def render(path=BASE):
    with (path/'EFFECTS.csv').open()as f:
        data={(r['metric'],r['seed']):r for r in csv.DictReader(f)if r['arm']=='mean'}
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="826" viewBox="0 0 1320 826" role="img">',
           '<title>ImageNet-R T2. Query and value spectrum donors for old-center error and new-class discrimination.</title>',
           '<desc>Two receiver directions are averaged within each of three seeds. The lower table gives marginal effects and interaction.</desc>']
    def box(x,y,w,h,fill,r=0):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{r}"/>')
    def txt(x,y,s,size=17,weight=400,fill=INK,align='start'):
        parts.append(f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{align}" fill="{fill}">{escape(str(s))}</text>')
    box(0,0,1320,826,BG)
    txt(42,41,'IMAGENET-R    /    T2     +     3  SEEDS     +     2  RECEIVER DIRECTIONS',15,700,TEAL)
    txt(42,87,'Q and V spectrum effects on center error and new-class learning',35,700)
    txt(42,121,'A = AdamW spectrum   ·   E = equalized spectrum   ·   Each block keeps the receiving update’s directions and Frobenius norm.',19,400,FAINT)
    for col,(name,title,unit,scale,unit2,color) in enumerate([
            ('I','Old-center transport error','I × 1,000    ·    lower is better',1000,'',TEAL),
            ('new_within','Within-new accuracy','Percent    ·    higher is better',1,' pp',RUST)]):
        x=42+col*630
        r=data[name,'mean']
        box(x,148,606,590,WHITE,14)
        txt(x+24,186,title,25,700)
        txt(x+24,215,unit,17,400,FAINT)
        txt(x+218,255,'Q from A',18,700,INK,'middle')
        txt(x+460,255,'Q from E',18,700,INK,'middle')
        for iy,v in enumerate('AE'):
            y=269+iy*93
            txt(x+19,y+48,'V from '+v,16,700)
            for j,q in enumerate('AE'):
                a=x+100+j*242
                k=q+v
                value=float(r[k])*scale
                delta=value-float(r['AA'])*scale
                good=(delta<0 if col==0 else delta>0)
                fill=('#e3f5ed'if good else '#fae9df')if abs(delta)>1e-10 else BG
                box(a,y,234,85,fill,7)
                txt(a+117,y+39,f'{value:.3f}',29,700,INK,'middle')
                note='AA reference'if k=='AA'else f'{delta:+.3f}{unit2} vs AA'
                if k!='AA' and abs(delta)<1e-10:
                    note='Same as AA'
                txt(a+117,y+65,note,16,500,FAINT if abs(delta)<1e-10 else (TEAL if good else RUST),'middle')
        txt(x+23,489,'Marginal changes from A to E'+(' (pp)'if col else ' (I × 1,000)'),18,700,color)
        box(x+22,508,562,1,RULE)
        for j,label in enumerate(('Seed','Q effect','V effect','Interaction')):
            txt(x+[25,241,395,575][j],535,label,16,700,FAINT,'end'if j else 'start')
        for i,seed in enumerate(['0','1','2','mean']):
            item=data[name,seed]
            y=571+38*i
            if i==3:
                box(x+17,y-26,572,38,BG,5)
            weight=700 if i==3 else 400
            txt(x+25,y,seed.capitalize(),18,weight)
            for j,k in enumerate(('phi_Q','phi_V','J')):
                n=scale*float(item[k])
                txt(x+[241,395,575][j],y,f'{n:+.3f}' if abs(n)>1e-8 else '0.000',18,weight,INK,'end')
    txt(42,777,'Green = favorable vs AA. Orange = unfavorable vs AA. Q and V effects add to the EE − AA contrast.',18,500,INK)
    txt(42,804,'Interaction is the signed difference of conditional effects. The preregistered test uses the mean absolute interaction.',17,400,FAINT)
    parts.append('</svg>')
    (path/'figure.svg').write_text('\n'.join(parts)+'\n',encoding='utf-8')


if __name__=='__main__':
    render()
