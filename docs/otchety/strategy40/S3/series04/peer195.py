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
        for j in tuple(chosen):
            bought = next(t for t in range(9*i-1,-1,-1) if fills[t,j]==1)
            paid = np.round(d['hour_o'][bought//9,bought%9,j],12)
            bound = peak = previous = low = high = None
            crossed = False
            for day in range(bought//9,i):
                if 9*day<bought:
                    continue
                marks = [np.round(v,12) for v in d['hour_c'][day,:,j] if math.isfinite(v)]
                if len(marks)!=9:
                    continue
                v=marks[-1]
                if low is None:
                    low,high=min(marks),max(marks)
                elif v>high:
                    crossed=True
                if peak is None or v>=peak:
                    if key=='A':
                        bound=min(marks)
                    elif key=='C' and peak is not None and previous<peak:
                        bound=previous
                    peak=v
                previous=v
            if key=='B' and crossed:
                bound=low
            last=np.round(d['hour_c'][i-1,8,j],12)
            ok = (last>paid and (key=='E' or low is not None) if key in 'EF'
                  else bound is not None and last>=bound)
            if not ok or not math.isfinite(last):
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
