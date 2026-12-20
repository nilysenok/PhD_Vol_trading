import numpy as np
from night3 import walk

LIVE = 'A'


def review(d,p,key,state,old,held,fills,trace):
    if not p.meeting:
        return None
    result = set(p.base)
    if p.init or key=='D':
        return result
    t = p.day-1
    if key=='A':
        scores = {}
        for j in p.first:
            value = p.x[j]
            cash = 0.
            if held[-1,j]:
                present = np.flatnonzero(held[:,j]==0)
                first = present[-1]+1 if len(present) else 0
                for day in range(first//9,t+1):
                    for h in np.where(d['hour_div'][day,:,j]>0)[0]:
                        if day*9+h>first:
                            cash += d['hour_div'][day,h,j]
            if cash:
                trace[j] = 1
                close = d['c'][t,j]
                value = min(1.,round(float(value*(1+cash/close)),12))
            scores[j] = value
        return set(sorted(scores,key=lambda j:(-scores[j],j))[:3])&p.passed
    def changes(j):
        return {day for day in range(t-4,t+1) if any(d['hour_div'][day,:,j]>0)}
    if key in 'CF':
        for j in p.base-old:
            event = changes(j)
            if not event:
                continue
            start = max(event)
            if not all(d['fresh'][start-1:t+1,j]):
                continue
            before = d['c'][start-1,j]
            if key=='C':
                before = next(v for v in d['hour_o'][start,:,j] if np.isfinite(v))
            earlier = [before]+list(d['c'][start:t,j])
            if round(float(d['c'][t,j]),12)>max(round(float(x),12) for x in earlier):
                trace[j] = 1
            else:
                trace[j] = 2
                result.remove(j)
        return result
    for a,b in zip(sorted(old-p.base),sorted(p.base-old)):
        dates = changes(a)|changes(b)
        seq = [walk(d,t+1,t-4,j) for j in (a,b)]
        if len(dates) in (0,5) or any(row is None for row in seq):
            continue
        def total(path):
            return round(sum(r for day,r in enumerate(path[0],t-4) if key=='E' or day not in dates),12)
        if total(seq[1])>total(seq[0]):
            trace[b] = 1
        else:
            result.remove(b)
            result.add(a)
            trace[b] = 2
    return result
