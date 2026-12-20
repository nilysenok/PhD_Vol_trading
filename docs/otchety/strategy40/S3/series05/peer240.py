import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        return p.base
    from daily3 import view
    eligible = (pick(p)-old)&set(view(d,i-1).first[3:])
    for j in p.first:
        if j not in eligible:
            continue
        active = d['hour_k'][i-2,8,j]
        bars = []
        time = None
        for b,new in enumerate(d['hour_k'][i-1,:,j]):
            a,c = d['hour_o'][i-1,b,j],d['hour_c'][i-1,b,j]
            if new and not active:
                time = b
            active = new
            if math.isfinite(a) and math.isfinite(c):
                bars.append((b,a,c))
        if not active or time not in [b for b,a,c in bars]:
            continue
        first,start,close = bars[0]
        if key in 'GA':
            high = max(c for b,a,c in bars)
            ordered = [b>time for b,a,c in bars if c==high]
            if not (all(ordered) if key=='G' else any(ordered)):
                continue
        elif key in 'EIB':
            rows = np.flatnonzero(d['fresh'][:i-1,j])
            last = d['c'][i-2,j]
            if len(rows)<125 or start<=last or close<=last:
                continue
            if key!='E' and time!=first:
                continue
            if key=='B':
                prev = max(d['c'][rows[-125:],j])
                hit = next((b for b,a,c in bars if np.round(c/max(c,prev),12)>=p.x[j]),None)
                if hit is None or hit<=time:
                    continue
        elif key!='D':
            passed = False
            for b,a,c in bars:
                if b==time and c<=start:
                    passed = False
                    break
                if (key=='F' or b>time) and (key=='J' or b!=bars[-1][0]) and c<=start:
                    passed = True
            if not passed:
                continue
        why[j] = 1+time
        return {j}|set(([v for v in p.first if v in old]+sorted(old-set(p.first)))[:2])
