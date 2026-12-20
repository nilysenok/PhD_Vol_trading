import math
import numpy as np
from daily3 import pick
def contribution(d,i,held,j):
    total=0.
    for t in range(9*(i-1),9*i):
        if not held[t,j] and not held[t-1,j]:
            continue
        a=d['hour_o'][i-1,t%9,j]
        if not math.isfinite(a):
            continue
        if held[t-1,j]:
            u=t-1
            while not math.isfinite(d['hour_c'][u//9,u%9,j]):
                u-=1
            total+=math.log(a/d['hour_c'][u//9,u%9,j])
        if held[t,j]:
            total+=math.log(d['hour_c'][i-1,t%9,j]/a)
    return int(np.rint(np.round(total,12)*1e12))

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    active = {j for j in old&actual if d['hour_k'][i-1,-1,j]}
    gone = old-p.base
    fresh = gone & active & p.prev
    prior = (gone & active)-p.prev
    chosen = fresh|prior
    record = s.setdefault('began',{})
    for j in fresh:
        record[j]=i
    def growth(j,day):
        a,b=d['hour_c'][day,8,j],d['hour_c'][i-1,8,j]
        if math.isfinite(a+b):
            return np.round(np.log(b/a),12)
    if key in 'AE':
        for j in prior:
            day=record[j]-1
            peers=[u for u in actual-{j} if (held[9*day+8:,u]!=0).all()]
            scores=[growth(u,day) for u in peers] if key=='A' else [0.]
            own=growth(j,day)
            if scores and None not in scores and own is not None:
                if own<np.round(np.median(scores),12):
                    chosen.remove(j)
    if key in 'BF':
        sums=s.setdefault('sums',{})
        for j in fresh:
            sums[j]=0
        if prior:
            day_values=[contribution(d,i,held,j) for j in range(len(held[-1]))]
            if key=='F' or sum(day_values)>0:
                for j in prior:
                    old_value=sums[j]
                    sums[j]+=day_values[j]
                    if old_value>0>=sums[j]:
                        chosen.discard(j)
    if key=='C':
        def average(group):
            values=[growth(j,i-2) for j in group]
            if values and None not in values:
                return np.round(sum(values)/len(values),12)
        l,r=average(old-p.prev),average(p.prev-old)
        if l is not None and r is not None and l<r:
            chosen-=prior
    for j in gone:
        if j in chosen:
            why[j] = 3 if j in fresh else 2
        else:
            why[j] = 1 if j in fresh else 5 if j in prior else 4
    if p.meeting or gone-chosen:
        final = chosen|(p.base&active)
        order = p.first + sorted(p.base-set(p.first))
        for j in order:
            if len(final)<3 and j in p.base:
                final.add(j)

        return final
    if gone:
        return old
