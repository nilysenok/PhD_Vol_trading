import math
import numpy as np
from daily3 import pick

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
    if key!='D':
        for j in list(chosen):
            if not d['fresh'][i-1,j]:
                chosen.remove(j)
                continue
            b=next(u for u in range(9*i-1,-1,-1) if fills[u,j]==1)
            price=round(d['hour_o'][b//9,b%9,j],12)
            if key=='E':
                if price>=round(d['c'][i-1,j],12):
                    chosen.remove(j)
                continue
            totals=[0]
            record=None
            for t in range(b,9*i):
                mark=round(d['hour_c'][t//9,t%9,j],12)
                if not math.isfinite(mark):
                    continue
                gain=round(math.log(mark/price)*10000000000)
                price=mark
                if record is None or gain>record:
                    record,place=gain,len(totals)
                totals.append(totals[-1]+gain)
            if key in 'AB':
                permit=totals[-1]>(record if key=='A' else totals[1])
            else:
                pivot=place if key=='C' else len(totals)//2
                permit=totals[pivot-1]>0 and totals[-1]>totals[pivot]
            if not permit:
                chosen.remove(j)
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
