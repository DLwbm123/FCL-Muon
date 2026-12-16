"""Correctness transitions relative to E. Deterministic descriptive analysis only."""
from statistics import mean
from summarize import ARMS, BASE, POINTS, index, write


def main():
    scores = index("PER_STAGE.csv", "seed stage arm")
    rows = []
    for seed in (0, 2, "all"):
        for arm in ARMS:
            group = [scores[s, t, arm] for s,t in POINTS if s == seed or seed == "all"]
            r = dict(seed=seed,arm=arm,points=len(group),
                     mean_aggregate_angle=mean(float(x["aggregate_angle_deg"]) for x in group),
                     mean_relative_change=mean(float(x["relative_change"]) for x in group))
            for label in ("val","old","new"):
                def total(field):
                    return sum(int(x[label+"_"+field]) for x in group)
                n = total("n")
                plus, minus = total("won"), total("lost")
                assert plus-minus == sum(int(x[label+"_hits"])-int(scores[int(x["seed"]),int(x["stage"]),"E"][label+"_hits"]) for x in group)
                r.update({label+"_"+k:v for k,v in dict(n=n,corrected=plus,regressed=minus,net=plus-minus,
                                                         changed=plus+minus,change_rate=100*(plus+minus)/n).items()})
            rows.append(r)
    write("TRANSITIONS.csv", rows)


if __name__ == "__main__":
    main()
