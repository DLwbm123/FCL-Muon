"""Rebuild the reported comparisons from the public, integer-count evidence."""
import csv
import math
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
EVIDENCE=('TRAINING','CHECKS','COUNTERS','PROBES','SOLVES','CLIENTS')
TRACKS='DM'
ARMS='FDM'
FIELDS='samples hits old_n new_n old_hits new_hits old_within_hits new_within_hits old_to_new new_to_old centered_hits'.split()
TOTAL='n start local after gain local_lost kept lost lost_old rescued extra_lost stage_kept kept_to_end final_hits'.split()


def read(f):
    with f.open() as h:
        return list(csv.DictReader(h))


def save(f,rows):
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def pct(a,b):
    return 100*a/b if b else None


def value(n):
    return '—' if n is None else f'{n:.3f}'


def index(rows,cols):
    result={tuple(int(row[k]) if k in ('stage','slot','round') else row[k] for k in cols.split()):row
            for row in rows}
    assert len(result)==len(rows)
    return result


def public_stages(data):
    src=HERE.parent
    base={int(r['stage']):r for r in read(src/'rounds_20261214/PER_STAGE.csv')
          if r['arm']=='F' and r['seed']=='0'}
    raw={int(r['stage']):r for r in read(src/'rrs_spectrum_replication_20261207/PER_STAGE.csv')
         if r['arm']=='equal' and r['seed']=='0' and r['basis']=='rrs'}
    tr=index(data['TRAINING'],'track stage')
    ctr=index(data['COUNTERS'],'track stage')
    rows=[]
    for t in range(1,11):
        for k in FIELDS:
            if k in raw[t]:
                assert int(base[t][k])==int(raw[t][k])
        for a in ARMS:
            ref=a=='F' or t==1
            x=base[t] if ref else tr[a,t]
            q={k:int(x[k]) for k in FIELDS}
            assert q['hits']==q['old_hits']+q['new_hits']<=q['samples']
            assert q['samples']==q['old_n']+q['new_n']
            assert all(q[k]==int(base[t][k]) for k in ('samples','old_n','new_n'))
            steps=None if t==1 else int(raw[t]['local_steps'])
            if not ref:
                assert int(x['checks'])==1 and int(x['steps'])==steps==int(ctr[a,t]['step_count'])
                assert int(ctr[a,t]['matrices'])==24*steps
                assert int(x['seed'])==0
            for g in ('old','new'):
                assert 0<=q[g+'_hits']<=q[g+'_within_hits']<=q[g+'_n']
            rows.append(dict(seed=0,track=a,stage=t,archived=int(ref),steps=steps,**q,
                all_pct=pct(q['hits'],q['samples']),old_pct=pct(q['old_hits'],q['old_n']),
                new_pct=pct(q['new_hits'],q['new_n']),centered_pct=pct(q['centered_hits'],q['samples']),
                old_within_pct=pct(q['old_within_hits'],q['old_n']),new_within_pct=pct(q['new_within_hits'],q['new_n'])))
    return rows


def summarize_stages(rows):
    out={}
    for a in ARMS:
        sub=[r for r in rows if r['track']==a]
        def avg(k):
            return mean(r[k+'_pct'] for r in sub[1:])
        out[a]=dict(aia_2_10=avg('all'),old=avg('old'),new=avg('new'),
               aia_1_10=mean(r['all_pct'] for r in sub),last=sub[-1]['all_pct'],
               last_old=sub[-1]['old_pct'],last_new=sub[-1]['new_pct'],
               old_within=avg('old_within'),new_within=avg('new_within'),centered=avg('centered'))
    for a,b in ('DM','DF','MF'):
        out[a+'-'+b]={k:v-out[b][k] for k,v in out[a].items()}
    return out


def pool(rows):
    totals={k:sum(int(r[k]) for r in rows) for k in TOTAL}
    z=totals
    assert z['gain']==z['kept']+z['lost'] and z['lost_old']<=z['lost']
    assert z['local']-z['start']==z['gain']-z['local_lost']
    return dict(**z,local_net=z['local']-z['start'],post_net=z['after']-z['start'],
        retention_pct=pct(z['kept'],z['gain']),end_pct=pct(z['stage_kept'],z['gain']),
        extra_kept=z['rescued']-z['extra_lost'])


def matched(data,rows):
    ref=index(rows,'track stage')
    points=index(data['CLIENTS'],'track stage round candidate slot')
    pred=index(data['PROBES'],'track stage round slot')
    bounds=index(data['SOLVES'],'track stage round candidate')
    checks=index(data['CHECKS'],'track')
    assert [len(x) for x in (points,pred,bounds,checks)]==[2700,900,180,2]
    rounds=[]
    for a in TRACKS:
        ck=checks[a,]
        assert int(ck['rounds'])==45 and float(ck['max_abs'])==0 and int(ck['rows'])==1350
        for t in range(2,11):
            for r in range(1,6):
                probes=[pred[a,t,r,k] for k in range(10)]
                weak=min(range(10),key=lambda k:float(probes[k]['fed']))
                assert sum(int(x['weak']) for x in probes)==1 and int(probes[weak]['weak'])==1
                for b in ARMS:
                    cells=[points[a,t,r,b,k] for k in range(10)]
                    for k,x in enumerate(cells):
                        f=points[a,t,r,'F',k]
                        assert all(x[y]==f[y] for y in ('n','start','local','gain','local_lost',
                                                       'stage_kept','weak','final_hits','local_margin_gain'))
                        assert 0<=int(x['kept_to_end'])<=min(int(x['kept']),int(x['stage_kept']))
                        assert int(x['kept'])-int(f['kept'])==int(x['rescued'])-int(x['extra_lost'])
                        assert int(x['weak'])==(k==weak)
                        assert int(x['gain'])==int(x['kept'])+int(x['lost'])
                        assert int(x['lost_old'])<=int(x['lost'])
                    stat=pool(cells)
                    assert stat['n']==ref[a,t]['new_n'] and stat['final_hits']==ref[a,t]['new_hits']
                    floor=min(float(x['margin_gain']) for x in cells)
                    sensitive=min(float(x['margin_gain']) for x in cells if int(x['n'])>=10)
                    fixed=float(cells[weak]['margin_gain'])
                    assert all(math.isfinite(x) for x in (floor,sensitive,fixed))
                    if b!='F':
                        sol=bounds[a,t,r,b]
                        assert 0<float(sol['ratio'])<=1.00001 and 0<float(sol['history_max'])<=1.00001
                        assert float(sol['gap'])>=-1e-5 and float(sol['utility'])>=-1.01e-6
                    rounds.append(dict(track=a,stage=t,round=r,candidate=b,**stat,
                              min_margin=floor,min_margin_n10=sensitive,weak_slot=weak,weak_margin=fixed))
    groups={}
    for a in TRACKS:
        for t in [*range(2,11),0]:
            for b in ARMS:
                sub=[q for q in rounds if q['track']==a and q['candidate']==b and
                     (not t or q['stage']==t)]
                assert len(sub)==(5 if t else 45)
                groups[a,t,b]=dict(track=a,stage=t,candidate=b,**pool(sub),
                    **{k:mean(x[k] for x in sub) for k in ('min_margin','min_margin_n10','weak_margin')})
    return rounds,groups


def report(rows,scores,groups,solves):
    main=scores['D-M']
    paired=[groups[a,0,'D']['kept']-groups[a,0,'M']['kept'] for a in TRACKS]
    msg='两条轨迹上的同轮保留数均支持最弱端目标' if min(paired)>0 else (
        '两条轨迹上的同轮保留数均支持样本加权目标' if max(paired)<0 else '两条轨迹未给出同方向的严格保留优势')
    lines=[
        '# 双预算谱聚合在 ImageNet-R 上的连续训练',
        '',
        f"**最弱端目标减样本加权目标的 T2–T10 AIA 为 {main['aia_2_10']:+.3f} pp，旧类 {main['old']:+.3f} pp，新类 {main['new']:+.3f} pp。** {msg}。配对到相同客户端更新时，在 D 与 M 两条轨迹上，D 比 M 分别多保留 {paired[0]:+d}、{paired[1]:+d} 图次，负数代表更少。",
        '',
        'D 优化各端相对本轮 FedAvg 的最小归一化间隔增益，M 按训练图数量加权。F 是原 RRS + 等谱 FedAvg 存档。seed 0，两条新轨迹共用已合并 T1，均从 T2 连续训练至 T10，未重训 F，未依据测试成绩挑选阶段。仅有一个种子，差值用于机制分析。',
        '',
        '## 阶段末的真实读出','',
        '原始全已见类竞争，OAT64 旧中心、Full rank64 散布和收缩 LDA。前三行是准确率百分数，后三行是百分点差，前四个指标的范围见表头。新旧准确率分别以该组测试图数为分母。',
        '',
        '| 轨迹 | AIA 2–10 | 旧 2–10 | 新 2–10 | AIA 1–10 | T10 | T10 旧 | T10 新 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,z in scores.items():
        fmt='+.3f' if '-' in name else '.3f'
        lines.append('| '+name+' | '+' | '.join(format(z[k],fmt) for k in
            ('aia_2_10','old','new','aia_1_10','last','last_old','last_new'))+' |')
    def trade(x,y):
        if x>0 and y>0:
            return '两组准确率都提高'
        if x<0 and y<0:
            return '两组准确率都降低'
        if x*y<0:
            return '新旧类发生取舍'
        return '至少有一组持平'
    at={a:[r for r in rows if r['track']==a] for a in ARMS}
    wins=sum(d['all_pct']>m['all_pct'] for d,m in zip(at['D'][1:],at['M'][1:]))
    lines+=['',f"按九阶段等权，D 相对 M 有 {wins}/9 期全已见准确率严格更高，{trade(main['old'],main['new'])}。T10 对 M 的全已见差为 {main['last']:+.3f} pp。组内预测时，D 相对 M 的旧类为 {main['old_within']:+.3f} pp，新类为 {main['new_within']:+.3f} pp。组内数值只用于拆分竞争误差。",'',
        '## 同一轮学到的命中有多少在聚合后仍然正确','',
        '每张当期新类测试图只用它所在客户端的本地模型评估。用阶段起点固定的临时全类头读取轮起点、本地端点和三个聚合结果。分母为轮起点错、本地对的图次。每一行比较使用相同的输入模型和十个本地端点。Fr 是这批端点的即时样本量加权 FedAvg，只有与轨迹同名的列被实际写入。F 存档没有完整本地端点。','',
        '| 轨迹 | 起点对→本地错 | 起点错→本地对 | Fr 保留 | D 保留 | M 保留 | D−M 保留率差 pp | 本轨迹阶段末仍对 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in TRACKS:
        f,d,m=[groups[a,0,k] for k in ARMS]
        cell=lambda z:f"{z['kept']} ({value(z['retention_pct'])}%)" if z['gain'] else '—'
        gap=value(pct(d['kept']-m['kept'],d['gain']))
        lines.append(f"| {a} | {d['local_lost']} | {d['gain']} | {cell(f)} | {cell(d)} | {cell(m)} | {gap} | {d['stage_kept']} |")
    lines+=['']
    for a in TRACKS:
        z=groups[a,0,a]
        lines.append(f"- {a} 轨迹本地净增 {z['local_net']:+d} 图次，实际聚合后净增 {z['post_net']:+d} 图次。聚合后丢失的 {z['lost']} 个本地新增命中中，有 {z['lost_old']} 个被判成旧类。相对 Fr 救回 {z['rescued']} 个，额外丢失 {z['extra_lost']} 个。")
    lines+=['','同一图像可跨轮重复，计数不代表独立图像。阶段末仍对是各轮本地新增命中在实际阶段末编码器和重建统计头下的命中数，包含后续更新和读出变化，不能归给单独一轮。所有测试诊断均在两条训练完成后只读重放。','',
        '## 最弱端目标是否改变实际间隔','',
        '下表为同轮 D 减 M，单位为正确新类相对最强旧类的分数差。先在每端计算平均间隔相对轮起点的变化，再计算各候选的最小值。固定端按训练侧 Fr 预测收益比例最低预选，不使用测试排名。敏感性列在每轮仅保留至少 10 张测试图的端。','',
        '| 轨迹 | 最小值差 | 固定端差 | 至少 10 张时最小值差 |',
        '|---|---:|---:|---:|']
    for a in TRACKS:
        d,m=[groups[a,0,b] for b in 'DM']
        lines.append('| '+a+' | '+' | '.join(f'{d[k]-m[k]:+.4f}' for k in ('min_margin','weak_margin','min_margin_n10'))+' |')
    lines+=['','最小间隔收益对应连续的代理量。它与准确率、同图保留数可能不同方向，不能以其中一项代替另一项。两条轨迹、九期、各端和各轮均有相关性，无跨种子统计推断。','',
        '## 约束和核验','']
    for a in TRACKS:
        subset=[q for q in solves if q['track']==a==q['candidate']]
        assert len(subset)==45
        lines.append(f"- {a} 实际部署的 45 轮中，回退 {sum(int(q['fallback']) for q in subset)} 轮，达到 300 步上限 {sum(int(q['iterations'])>=300 for q in subset)} 轮。最大可行值与上界间距 {max(float(q['gap']) for q in subset):.6g}，最大步长比 {max(float(q['ratio']) for q in subset):.8f}，最大历史谱比 {max(float(q['history_max']) for q in subset):.8f}，平均历史响应 Frobenius 范数比 {mean(float(q['history_fro']) for q in subset):.4f}。")
    lines+=['','T2 初始基底与 F 逐张量一致。两次载入后的 T2 第一轮十端本地因子及三个候选完全相同。每条轨迹有 9 次阶段检查点重载、45 次聚合，T1 起逐轮重放的最终 QKV 权重最大绝对差均为 0。求解器触及迭代上限不代表收敛，数值间距只约束一阶模型。','',
        'D 和 M 在同一 64 维池内每轮限秩 32，阶段累计秩可高于固定基 F。按每轮每端发送 12 × 1536 × 64 个 FP32 投影梯度元素计算，十端共 47.186 MB/轮。候选池按阶段发送为 23.593 MB/阶段，所选输入基为 11.796 MB/轮。以上为十进制理论载荷，未包括临时头、网络开销及既有训练传输。两个目标复用同一轮的梯度。F 不承担这部分开销。','',
        '[协议](PROTOCOL_ZH.md) · [阶段计数](PER_STAGE.csv) · [汇总](SUMMARY.csv) · [逐阶段保留](STAGE_RETENTION.csv) · [逐轮保留](ROUNDS.csv) · [匿名逐端](CLIENTS.csv) · [数值核验](SOLVES.csv) · [重放](CHECKS.csv)']
    return '\n'.join(lines)+'\n'


def generate(src,out):
    data={name:read(src/(name+'.csv')) for name in EVIDENCE}
    assert len(data['TRAINING'])==len(data['COUNTERS'])==18
    rows=public_stages(data)
    scores=summarize_stages(rows)
    rounds,groups=matched(data,rows)
    save(out/'PER_STAGE.csv',rows)
    save(out/'SUMMARY.csv',[dict(contrast=k,**v) for k,v in scores.items()])
    save(out/'ROUNDS.csv',rounds)
    save(out/'STAGE_RETENTION.csv',list(groups.values()))
    (out/'RESULTS_ZH.md').write_text(report(rows,scores,groups,data['SOLVES']))


if __name__=='__main__':
    target=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    target.mkdir(parents=True,exist_ok=True)
    generate(HERE,target)

