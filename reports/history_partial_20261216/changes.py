"""Post hoc split of classification changes. No decisions depend on this table."""
from statistics import mean
from summarize import ARMS, BASE, POINTS, index, read, write


def analyze():
    scores = index("PER_STAGE.csv", "seed stage arm")
    customers = index("CLIENTS.csv", "seed stage arm slot")
    rows = []
    for arm in ("E", "U", "X", "D"):
        for s,t in POINTS:
            h = scores[s,t,"H"]
            r = scores[s,t,arm]
            a = [customers[s,t,"H",i] for i in range(10)]
            b = [customers[s,t,arm,i] for i in range(10)]
            assert all(y["n"] == z["n"] for y, z in zip(a,b))
            d = [int(y["hits"])-int(z["hits"]) for y,z in zip(a,b)]
            gain = dict()
            for split in ("val", "old", "new"):
                vals = {name:int(h[split+"_"+name])-int(r[split+"_"+name])
                        for name in ("hits", "within", "stolen", "cross")}
                assert vals["within"]-vals["stolen"] == vals["hits"]
                gain.update({split+"_"+name:v for name,v in vals.items()})
            assert sum(d) == gain["val_hits"]
            rows.append(dict(seed=s,stage=t,reference=arm,**gain,
                             val_client_wins=sum(x>0 for x in d),val_client_ties=sum(x==0 for x in d),
                             val_client_losses=sum(x<0 for x in d),
                             val_equal_client_delta=mean(100*x/int(y["n"]) for x,y in zip(d,a)),
                             val_smallest_n=min(int(y["n"]) for y in a)))
    write("CHANGE_COUNTS.csv", rows)
    sums=[]
    for arm in ("E","U","X","D"):
        selected = [r for r in rows if r["reference"] == arm]
        sums.append(dict(reference=arm,**{k:sum(r[k] for r in selected)
                          for k in rows[0] if k not in ("seed","stage","reference","val_equal_client_delta","val_smallest_n")},
                         val_equal_client_delta=mean(r["val_equal_client_delta"] for r in selected)))
    write("CHANGE_SUMS.csv",sums)


if __name__ == "__main__":
    analyze()
