"""Descriptive client concentrations from assignment counts only. No image reads."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean,median


def counts(manifest,task):
    labels=manifest['labels']['train']
    hist=[Counter(int(labels[i]) for i in group) for group in manifest['partitions']['train'][task-1]]
    assert len(hist)==10
    def train(n):
        return n-(min(n-1,max(1,int(n*.2))) if n>1 else 0)
    sizes=[sum(train(n) for n in h.values()) for h in hist]
    rows=[]
    for cl in range((task-1)*20,task*20):
        freq=[train(h[cl]) for h in hist]
        n=sum(freq)
        rows.append(dict(total=n,active=sum(m>0 for m in freq),
                         singleton=sum(m==1 for m in freq),largest=max(freq)/n,
                         effective=n*n/sum(m*m for m in freq)))
    return sizes,rows


def report(tab):
    vals=[w for p in tab if p['task']>1 for w in p['data']]
    print('All active-stage class-by-seed assignments',len(vals))
    for key in ['active','effective','largest']:
        a=[w[key] for w in vals]
        print(key,mean(a),median(a))
    print('One client',sum(p['active']==1 for p in vals))
    print('At least 80 percent at one client',sum(p['largest']>=.8 for p in vals))
    print('Effective clients <2',sum(p['effective']<2 for p in vals))
    print('Image-weighted concentration',sum(p['largest']*p['total'] for p in vals)/sum(p['total'] for p in vals))
    print('Mean concentration index',mean(1/p['effective'] for p in vals))


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    tab=json.loads((root/'CONCENTRATION.json').read_text())
    for p in tab:
        row=json.loads((root/'records'/f"point_{p['seed']}_{p['task']}.json").read_text())
        assert row['train_total']==p['train_total'] and len(p['data'])==20
        if p['task']>1:
            z=row['fit']['FF']
            assert sum(v['active'] for v in p['data'])==z['cell_count']
            assert sum(v['singleton'] for v in p['data'])==z['singleton_cells']
            assert sum(v['active']>=2 for v in p['data'])==z['shared_classes']
            assert sum(v['total'] for v in p['data'])==z['samples']
    report(tab)
