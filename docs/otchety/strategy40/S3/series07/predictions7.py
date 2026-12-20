"""Monthly purged forecasting. Preserve all five decisions and all six pair contrasts."""
from collections import defaultdict
from math import fsum
import numpy as np
from admit7 import cond as c

MODELS = [c.BASE,c.RAW,c.DELTA,c.QUAD,c.QDELTA]
PAIRS = [(2,0),(1,0),(2,1),(3,0),(4,3),(4,0)]


def forecasts(rows):
    c._validate(rows)
    groups = defaultdict(list)
    for r in sorted(rows,key=lambda x:(x.order,x.symbol)):
        groups[(r.day.year,r.day.month)].append(r)
    train,scored = [],[]
    for _,test in groups.items():
        first = test[0].day.replace(day=1)
        assert all(r.known.astimezone(c.CLOCK).date()<first for r in train)
        if len(train)>=128 and len({r.day for r in train})>=63:
            estimates,_ = c._predict(train,test,1.,True)
            for i,r in enumerate(test):
                scored.append((r,{k:c._score(r,float(estimates[k][i])) for k in MODELS}))
        train.extend(test)
    return scored


def summary(scored,prior):
    if not scored:
        return None
    def one(a,b):
        values = c._metrics(scored,a,b)
        fills = sum(z[a].filled for _,z in scored)
        overlap = values['both']+values['fills_changed']
        before = fsum(prior[x.day,x.symbol]*(int(z[a].filled)-int(z[b].filled)) for x,z in scored)
        values.update(fills=fills,overlap=values['both']/overlap if overlap else None,
                      before=before,break_even=(values['new_net']/fills+.1 if fills else None))
        assert abs(values['net_delta']-values['added_net']+values['dropped_net'])<1e-8
        return values
    return [one(MODELS[i],MODELS[j]) for i,j in PAIRS]


def measure(rows,path,prior):
    scored = forecasts(rows)
    with path.open('xb') as f:
        np.savez_compressed(f,days=[str(r.day) for r,z in scored],
             tickers=[r.symbol for r,z in scored],forecast=[[z[k].forecast for k in MODELS] for r,z in scored],
             net=[r.gross-r.fee for r,z in scored],paid=[r.fill is not None for r,z in scored],
             before=[prior[r.day,r.symbol] for r,z in scored],gross=[r.gross for r,z in scored],
             available=[bool(r.x[-1]) for r,z in scored])
    def groups(key):
        buckets = defaultdict(list)
        for r,z in scored:
            buckets[key(r)].append((r,z))
        return {k:summary(v,prior) for k,v in sorted(buckets.items())}
    def halves(r):
        return 'first' if r.day.year<=2018 else 'second'
    return dict(parts=groups(halves),year=groups(lambda r:str(r.day.year)),symbol=groups(lambda r:r.symbol),
                available=groups(lambda r:halves(r)+str(int(r.x[-1]))),total=summary(scored,prior))
