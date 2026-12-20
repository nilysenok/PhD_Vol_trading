import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    from daily3 import view
    for j in range(17):
        on = d['hour_k'][i-2,8,j]
        for b,new in enumerate(d['hour_k'][i-1,:,j]):
            if not new:
                s.pop(j,None)
            elif not on:
                s[j] = i-1,b,old.copy()
            on = new
    if p.meeting:
        return p.base
    prior = view(d,i-1)
    for j in p.first[:3]:
        if j in old or j not in p.passed or not d['hour_k'][i-1,8,j]:
            continue
        if key!='D':
            if j not in s:
                continue
            day,b,then = s[j]
            if (key=='E')!=(day==i-1):
                continue
            c = d['hour_c'][day,b,j]
            if key!='E' and not math.isfinite(c):
                continue
            if key in 'ABI':
                record = c
                peak = False
                back = key=='I'
                done = None
                for t in range(day,i):
                    for price in d['hour_c'][t,b+1 if t==day else 0:,j]:
                        if not math.isfinite(price):
                            continue
                        peak = price>record
                        record = max(price,record)
                        if price<=c:
                            back = True
                        elif back and done is None:
                            done = t
                if key=='A' and not peak or key!='A' and done!=i-1:
                    continue
            if key in 'AG' and j not in prior.first[3:]:
                continue
            if key in 'CJ':
                if j not in prior.first:
                    continue
                eligible = old&then if key=='C' else old
                others = set(p.first[p.first.index(j)+1:])&set(prior.first[:prior.first.index(j)])
                if not any((p.x[j],-j)>(prior.x[m],-m) for m in others&eligible):
                    continue
        why[j] = 1
        keep = [k for k in p.first if k in old]+sorted(old-set(p.first))
        return set(keep[:2])|{j}
