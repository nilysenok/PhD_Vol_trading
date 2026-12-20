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
    values = s.setdefault('sums',{})
    def parts(t,j):
        x,y,z = d['hour_c'][t-1,-1,j],d['hour_o'][t,0,j],d['hour_c'][t,-1,j]
        if not all(map(math.isfinite,(x,y,z))):
            return None
        return (int(np.rint(np.round(np.log(y/x),12)*1e12)),
                int(np.rint(np.round(np.log(z/y),12)*1e12)))
    if key!='D':
        for j in fresh:
            values[j] = 0
            if key=='C':
                first = next(u for u in range(len(fills)-1,-1,-1) if fills[u,j]==1)//9
                for t in range(first+1,i):
                    day = parts(t,j)
                    if day is None:
                        values[j] = 0
                        break
                    values[j] += max(0,day[0])
                if not values[j]:
                    chosen.remove(j)
        for j in prior:
            day = parts(i-1,j)
            if day is None:
                chosen.remove(j)
                continue
            x,y = day
            values[j] += y if key=='B' else x if key=='C' else x+y
            leave = (x<0 and y<0) if key=='A' else (x+y<0) if key=='E' else values[j]<=0
            if leave:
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
