"""Validate the paired archive, then recompute the report using Python 3.10+."""
import csv
import math
import sys
from pathlib import Path
from statistics import mean
from itertools import product
from html import escape

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'history_propagation_20261217'
ARMS = {'pca':'adamw','rrs':'equal'}
LABEL = {'pca':'PCA + AdamW','rrs':'RRS + 等谱'}
METHODS = ('R','F','Full','F57','rd','fd','J')
PLAN = [(b,s) for s in range(3) for b in ARMS]
WINDOWS = {'T2-10':(2,10),'T5-10':(5,10),'T2-4':(2,4),'T5-9':(5,9),'T10':(10,10),'T1-10':(1,10)}
COUNT = ('samples','hits','old_n','new_n','old_hits','new_hits','old_within_hits',
         'old_to_new','new_to_old','new_within_hits','old_gain','old_loss','new_gain','new_loss')
ERROR = ('mu_mse','scatter_rel','mu_mse64','scatter_rel64')
METRICS = ('all','old','new','within_old','within_new','old_to_new','new_to_old',*ERROR)


def read(p):
    with p.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def save(name, rows):
    assert rows
    path=HERE/name
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def import_files(folder):
    for name,stem in [('PER_STAGE.csv','points'),('CHECKS.csv','verified'),('FITS.csv','fits')]:
        result=[]
        for i,(b,s) in enumerate(PLAN):
            rows=read(folder/f'{stem}_{i}.csv')
            assert rows and all((r['basis'],int(r['seed']))==(b,s) for r in rows)
            result.extend(rows)
        save(name,result)


def num(v):
    x=float(v)
    assert math.isfinite(x)
    return x


def check(rows,checks,fits):
    assert len(checks)==len(set((r['basis'],int(r['seed'])) for r in checks))==6
    assert len(fits)==54 and len(rows)==420
    for r in checks+fits+rows:
        assert r['arm']==ARMS[r['basis']] and int(r['seed']) in range(3)
        for k,v in r.items():
            if k not in ('basis','seed','arm','method') and v!='':
                num(v)
    for r in checks:
        assert int(r['stages'])==int(r['checked_R'])==int(r['checked_J'])==10
        assert num(r['terminal_abs'])==0 and int(r['reference_loaded'])==24000
    assert {(r['basis'],int(r['seed']),int(r['stage'])) for r in fits}=={
        (b,s,t) for b,s in PLAN for t in range(2,11)}
    refs={(r['basis'],int(r['seed']),int(r['stage']),r['cell']):r for r in read(BASE/'PER_STAGE.csv')
          if r['condition']=='default' and ARMS.get(r['basis'])==r['arm']}
    records={(r['basis'],int(r['seed']),int(r['stage']),r['method']):r for r in rows}
    for b,s in PLAN:
        for t,m in product(range(1,11),METHODS):
            r=records[b,s,t,m]
            c={k:int(r[k]) for k in COUNT}
            assert all(x>=0 for x in c.values())
            a=records[b,s,t,'R']
            for k in ('samples','old_n','new_n'):
                assert c[k]==int(a[k])
            assert c['hits']==c['old_hits']+c['new_hits'] and c['samples']==c['old_n']+c['new_n']
            for k,other in [('new','old'),('old','new')]:
                assert c[k+'_hits']<=c[k+'_within_hits']<=c[k+'_n']
                assert c[k+'_hits']+c[k+'_to_'+other]<=c[k+'_n']
                assert c[k+'_hits']-int(a[k+'_hits'])==c[k+'_gain']-c[k+'_loss']
            if m in ('R','J'):
                ref=refs[b,s,t,'actual' if m=='R' else 'joint']
                assert all(c[k]==int(ref[k]) for k in COUNT[:10]),(b,s,t,m)
            if t==1:
                assert c['old_n']==0 and all(r[k]=='' for k in ERROR) and c['hits']==int(a['hits'])
            else:
                assert all(num(r[k])>=0 for k in ERROR)
                if m=='J':
                    assert max(num(r[k]) for k in ERROR[2:])<1e-12
                if m in ('F57','fd','rd'):
                    pair=records[b,s,t,'R' if m=='rd' else 'F']
                    assert num(r['mu_mse'])==num(pair['mu_mse'])
    return records


def values(r):
    c={k:int(r[k]) for k in COUNT}
    v={'all':100*c['hits']/c['samples']}
    if int(r['stage'])>1:
        for k,other in [('old','new'),('new','old')]:
            v[k]=100*c[k+'_hits']/c[k+'_n']
            v['within_'+k]=100*c[k+'_within_hits']/c[k+'_n']
            v[k+'_to_'+other]=100*c[k+'_to_'+other]/c[k+'_n']
        v.update({k:num(r[k]) for k in ERROR})
    return v


def summarize(records):
    raw={key:values(r) for key,r in records.items()}
    result={}
    rows=[]
    for b,m,(name,(lo,hi)) in product(ARMS,METHODS,WINDOWS.items()):
        cols=METRICS if lo>1 else ('all',)
        for s in (0,1,2,'mean'):
            if s=='mean':
                v={k:mean(result[b,i,m,name][k] for i in range(3)) for k in cols}
            else:
                v={k:mean(raw[b,s,t,m][k] for t in range(lo,hi+1)) for k in cols}
            result[b,s,m,name]=v
            rows.append(dict(basis=b,arm=ARMS[b],seed=s,method=m,window=name,
                             **{k:v.get(k,'') for k in METRICS}))
    save('SUMMARY.csv',rows)
    pairs=[]
    for b,s in PLAN:
        for t in range(2,11):
            a,f=(raw[b,s,t,k] for k in ('R','F'))
            pairs.append(dict(basis=b,arm=ARMS[b],seed=s,stage=t,
                **{'delta_'+k:f[k]-a[k] for k in METRICS},
                **{'reduction_pct_'+k:100*(1-f[k]/a[k]) for k in ERROR[:2]}))
    save('PAIRED_STAGE.csv',pairs)
    return result,raw


def compare(result,b,s='mean',candidate='F',baseline='R'):
    def val(arm,metric,window='T5-10'):
        return result[b,s,arm,window][metric]
    def diff(metric,window='T5-10'):
        return val(candidate,metric,window)-val(baseline,metric,window)
    return dict(basis=b,arm=ARMS[b],seed=s,method=candidate,reference=baseline,
                **{k+'_reduction_pct':100*(1-val(candidate,k)/val(baseline,k)) for k in ERROR[:2]},
                **{k+'_delta_pp':diff(k) for k in METRICS[:7]},
                aia_delta_pp=diff('all','T2-10'),ten_delta_pp=diff('all','T1-10'),
                last_delta_pp=diff('all','T10'))


def decide(result):
    gates={}
    differences=[]
    for b in ARMS:
        for candidate,baseline in [('F','R'),('Full','R'),('F','Full'),('F57','R'),('fd','rd')]:
            differences.extend(compare(result,b,s,candidate,baseline) for s in (0,1,2,'mean'))
        v=compare(result,b)
        wins={k:sum(compare(result,b,i)[k]>0 for i in range(3))
              for k in ['mu_mse_reduction_pct','scatter_rel_reduction_pct','aia_delta_pp']}
        history=all(v[k]>0 and wins[k]>=2 for k in ('mu_mse_reduction_pct','scatter_rel_reduction_pct'))
        accuracy=(v['aia_delta_pp']>0 and wins['aia_delta_pp']>=2
                  and v['old_delta_pp']>=0 and v['new_delta_pp']>=0)
        gates[b]=dict(**v,**{'n_positive_'+k:n for k,n in wins.items()},
                      history=int(history),accuracy=int(accuracy),passed=int(history and accuracy))
    save('CONTRASTS.csv',differences)
    save('GATE.csv',list(gates.values()))
    return gates


def report(result,raw,gates,checks):
    fmt=lambda x:f'{x:+.3f}'
    okay=lambda v:'通过' if v else '未通过'
    lines=['# 固定 T1 坐标与原递推的六轨迹配对验证','',
        'ImageNet-R，α=0.05，十端全参与。每种子共用 T1，后续编码器轨迹固定。没有重训、调参或更换分类器。',
        '', '[事前协议](PROTOCOL_ZH.md) · [阶段命中和误差](PER_STAGE.csv) · [逐期差值](PAIRED_STAGE.csv) · [判定](GATE.csv) · [复算](README.md)','']
    passing=[LABEL[b] for b in gates if gates[b]['passed']]
    if not passing:
        lines.append('**两条轨迹都未同时达到历史统计与分类判据。** 本轮不支持用固定坐标替换原递推。')
    elif len(passing)==1:
        lines.append(f'**只有 {passing[0]} 满足两项判据。** 结果只支持在该轨迹继续验证。')
    else:
        lines.append('**两条轨迹均通过方向筛查。** 结果支持进一步验证固定坐标，不构成跨数据集或联邦聚合证据。')
    lines.extend(['','R 为存档 OAT64 中心 + Full 散布。F 按当期样本等权估计固定 T1 坐标中的变化，联合矩采用 rank64。正的误差降幅表示改善，准确率差为 F 减 R，单位为百分点。','',
        '## 1　主结果','',
        '|轨迹|T5–10 中心误差降幅|散布误差降幅|旧类差|新类差|T2–10 AIA 差|统计|分类|',
        '|---|---:|---:|---:|---:|---:|---|---|'])
    for b,v in gates.items():
        lines.append(f"|{LABEL[b]}|{v['mu_mse_reduction_pct']:+.2f}%|{v['scatter_rel_reduction_pct']:+.2f}%|"
                     f"{v['old_delta_pp']:+.3f}|{v['new_delta_pp']:+.3f}|{v['aia_delta_pp']:+.3f}|"
                     f"{okay(v['history'])}|{okay(v['accuracy'])}|")
    lines.extend(['','|轨迹|读出|T5–10 中心误差|散布误差|旧类 %|新类 %|T2–10 AIA %|十期 AIA %|T10 %|',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for b,m in product(ARMS,('R','F','J')):
        def pick(w):
            return result[b,'mean',m,w]
        mid=pick('T5-10')
        lines.append(f"|{LABEL[b]}|{m}|{mid['mu_mse']:.6f}|{mid['scatter_rel']:.6f}|{mid['old']:.3f}|"
                     f"{mid['new']:.3f}|{pick('T2-10')['all']:.3f}|{pick('T1-10')['all']:.3f}|{pick('T10')['all']:.3f}|")
    lines.extend(['','J 使用历史训练图重算 rank64，只有审计器可以访问。其散布相对稠密真值仍可能有编码误差。所有读出使用相同的当期类统计。每期先算准确率，再按阶段和种子等权平均。',''])
    for b,v in gates.items():
        fail=[]
        if v['mu_mse_reduction_pct']<=0 or v['n_positive_mu_mse_reduction_pct']<2:
            fail.append('中心误差')
        if v['scatter_rel_reduction_pct']<=0 or v['n_positive_scatter_rel_reduction_pct']<2:
            fail.append('散布误差')
        if v['aia_delta_pp']<=0 or v['n_positive_aia_delta_pp']<2:
            fail.append('AIA')
        if v['old_delta_pp']<0:
            fail.append('旧类准确率')
        if v['new_delta_pp']<0:
            fail.append('新类准确率')
        message='、'.join(fail)+'未达标。' if fail else '所有预设方向均满足。'
        lines.append(f"**{LABEL[b]}** 的三个种子中，中心误差下降 {v['n_positive_mu_mse_reduction_pct']} 个，"
                     f"散布误差下降 {v['n_positive_scatter_rel_reduction_pct']} 个，"
                     f"AIA 提高 {v['n_positive_aia_delta_pp']} 个。{message}")
        for group,title in [('old','旧'),('new','新')]:
            a=v['within_'+group+'_delta_pp']
            k=v[group+'_delta_pp']
            lines.append(f"T5–T10 {title}类仅在组内竞争时变化 {a:+.3f} pp，加入另一组后额外失分的变化为 {a-k:+.3f} pp，最终净变化 {k:+.3f} pp。")
        lines.append('')
    lines.extend(['## 2　种子与阶段','',
                  '|轨迹|种子|中心误差降幅|散布误差降幅|旧类差|新类差|T2–10 AIA 差|T10 总体差|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for b,s in PLAN:
        v=compare(result,b,s)
        lines.append(f"|{LABEL[b]}|{s}|{v['mu_mse_reduction_pct']:+.2f}%|{v['scatter_rel_reduction_pct']:+.2f}%|"
                     f"{v['old_delta_pp']:+.3f}|{v['new_delta_pp']:+.3f}|{v['aia_delta_pp']:+.3f}|{v['last_delta_pp']:+.3f}|")
    lines.extend(['','![六条轨迹的配对阶段差](STAGES.svg)','',
                  '图中按同种子、同阶段配对，误差采用两组三种子均值之比。竖线从 T5 开始标出主要历史窗口。','',
                  '## 3　额外对照','',
                  '|轨迹|候选减参照|中心误差降幅|散布误差降幅|旧类差|新类差|T2–10 AIA 差|',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for b,(m,k) in product(ARMS,[('Full','R'),('F','Full'),('F57','R'),('fd','rd')]):
        v=compare(result,b,'mean',m,k)
        lines.append(f"|{LABEL[b]}|{m} − {k}|{v['mu_mse_reduction_pct']:+.2f}%|{v['scatter_rel_reduction_pct']:+.2f}%|"
                     f"{v['old_delta_pp']:+.3f}|{v['new_delta_pp']:+.3f}|{v['aia_delta_pp']:+.3f}|")
    lines.extend(['','Full 去掉原 OAT 权重。F 与 Full 的比较在相同等权条件下进行，仍同时改变坐标和记录方式。F57 限制联合历史包的字节，fd 与 rd 保持各自的映射和中心，仅切换为稠密散布。均不参与判定。',''])
    for b in ARMS:
        a=compare(result,b)['aia_delta_pp']
        u=compare(result,b,'mean','F','Full')['aia_delta_pp']
        q=compare(result,b,'mean','F57','R')['aia_delta_pp']
        d=compare(result,b,'mean','fd','rd')['aia_delta_pp']
        same=lambda x:(x>0)==(a>0) and (x<0)==(a<0)
        lines.append(f"**{LABEL[b]}** 的主 AIA 差为 {fmt(a)} pp。等权参照、限制历史包、稠密散布下分别为 {fmt(u)}、{fmt(q)}、{fmt(d)} pp。"
                     +('三个辅助比较与主比较方向一致。' if all(map(same,(u,q,d))) else '至少一个辅助比较与主比较方向不同，解释需限定读出条件。'))
    peak=max(num(r['peak_allocated_mib']) for r in checks)
    gap=max(num(r['t1_mean_abs']) for r in checks)
    lines.extend(['','## 4　复现与边界','',
        f'两条轨迹各三个种子，T1 复用相同起点。R 与 J 各 60 个阶段记录的原始计数均与存档一致，六条末态 QKV 最大绝对误差均为 0。T1 合并后重建与存档起点的中心最大绝对差为 {gap:.3g}，单轨迹峰值张量分配最高 {peak:.1f} MiB。',
        '', '三个种子是配对重复，阶段和图像不能视为独立种子。此次只检查历史记录方式，不能判断真实客户端共享映射的冲突谱或某种新聚合是否有用。未执行新训练。',
        '', '[原始检查](CHECKS.csv) · [映射诊断](FITS.csv) · [窗口汇总](SUMMARY.csv) · [比较](CONTRASTS.csv)'])
    (HERE/'RESULTS_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def plot(raw):
    width=1152
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 894" width="{width}" height="894">',
         '<title>ImageNet-R · fixed coordinates against original transport over time</title>',
         '<rect width="100%" height="100%" fill="#fafafa"/>',
         '<g font-family="system-ui, sans-serif" fill="#162e43">']
    def text(x,y,label,size=14,anchor='start',color='#162e43',weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(label)}</text>')
    def line(x0,y0,x1,y1,color='#d2dce6',w=1):
        svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="{w}"/>')
    text(28,41,'ImageNet-R    /    Fixed coordinates vs. original transport',24,weight=650)
    text(28,70,'3 paired seeds     ·     Positive values favor fixed coordinates     ·     Shaded region covers T5–T10',15)
    colors={'pca':'#17698b','rrs':'#b24b29'}
    labels={'pca':'PCA + AdamW','rrs':'RRS + equal spectrum'}
    for i,b in enumerate(ARMS):
        line(30+260*i,100,62+260*i,100,colors[b],4)
        text(74+260*i,106,labels[b],16,color=colors[b],weight=600)
    for j,(k,title) in enumerate([
        ('mu_mse','Center MSE reduction (%)'),('scatter_rel','Scatter error reduction (%)'),
        ('old','Old-class accuracy change (pp)'),('new','New-class accuracy change (pp)'),
        ('all','All-seen accuracy change (pp)'),('within_new','Within-new accuracy change (pp)')]):
        x0=85+j%2*566
        y0=176+j//2*238
        w=456
        h=148
        def series(b):
            def val(t,m):
                return mean(raw[b,s,t,m][k] for s in range(3))
            return [(100*(1-val(t,'F')/val(t,'R')) if k in ERROR else val(t,'F')-val(t,'R')) for t in range(2,11)]
        ys={b:series(b) for b in ARMS}
        amp=max(0.01,max(abs(v) for group in ys.values() for v in group))
        step=10**(math.floor(math.log10(amp))-1)
        bound=math.ceil(amp/step)*step
        def X(u): return x0+w*u/8
        def Y(v): return y0+h*(1-v/bound)/2
        text(x0-53,y0-20,title,17,weight=600)
        svg.append(f'<rect x="{X(2.5)}" y="{y0}" width="{X(8)-X(2.5)}" height="{h}" fill="#e8eff3"/>')
        for v in (-bound,0,bound):
            line(x0,Y(v),X(8),Y(v),'#91a2b3' if v==0 else '#ccd8df')
            text(x0-9,Y(v)+4,f'{v:.3g}',13,'end')
        for u in range(9):
            text(X(u),y0+h+23,f'T{u+2}',13,'middle')
        for b,group in ys.items():
            pairs=' '.join(f'{X(u):.2f},{Y(v):.2f}' for u,v in enumerate(group))
            svg.append(f'<polyline points="{pairs}" fill="none" stroke="{colors[b]}" stroke-width="2.8"/>')
            for u,v in enumerate(group):
                svg.append(f'<circle cx="{X(u)}" cy="{Y(v)}" r="3.9" fill="{colors[b]}"><title>{labels[b]}, T{u+2}, {v:+.4f}</title></circle>')
    text(29,866,'The two error panels use dense historical training statistics as the reference. No historical samples inform the readout.',14)
    svg.append('</g></svg>')
    (HERE/'STAGES.svg').write_text('\n'.join(svg)+'\n',encoding='utf-8')


def main():
    if len(sys.argv)>1:
        import_files(Path(sys.argv[1]))
    rows=read(HERE/'PER_STAGE.csv')
    checks=read(HERE/'CHECKS.csv')
    r=check(rows,checks,read(HERE/'FITS.csv'))
    result,raw=summarize(r)
    gates=decide(result)
    report(result,raw,gates,checks)
    plot(raw)
    print('validated',len(rows),len(checks), {b:g['passed'] for b,g in gates.items()})


if __name__=='__main__':
    main()
