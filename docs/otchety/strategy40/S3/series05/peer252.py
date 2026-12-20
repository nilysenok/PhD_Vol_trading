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
        s.clear()
        return p.base
    if len(old)!=3 or not old.issubset(p.first) or s.get('taken'):
        return
    def complete(t,j):
        return all(np.isfinite(d['hour_o'][t,:,j])) and all(np.isfinite(d['hour_c'][t,:,j]))
    def solid(j):
        return complete(i-1,j) and complete(i-2,j)
    new = [j for j in p.first if j not in old and j in p.passed&p.active]
    sellers = [j for j in reversed(p.first) if j in old]
    if not new:
        return
    x,y = new[0],sellers[0]
    if not solid(x):
        why[x] = 1
    if not solid(y):
        why[y] = 2
    if key in ('C','J'):
        x = next((j for j in new if solid(j)),None)
        if key=='C':
            y = next((j for j in sellers if solid(j)),None)
        if x is None or y is None or not solid(y):
            return
    def score(t,j):
        val = np.round(d['hh'][t,j],12)
        if d['fresh'][t,j] and math.isfinite(val) and val>0:
            return val
        return np.nan
    if not all(score(t,x)>score(t,y) for t in (i-1,i-2)):
        return
    if key=='E' and any(not complete(i-1,j) for j in range(len(p.x))):
        return
    if key=='F' and (not solid(x) or not solid(y)):
        return
    if key=='A' and not solid(x) or key=='G' and not complete(i-1,x):
        return
    if key=='B' and not complete(i-1,y) or key=='I':
        value = next((score(t,y) for t in range(i-2,-1,-1)
                      if complete(t,y) and math.isfinite(score(t,y))),np.inf)
        if value>=p.x[x]:
            return
    s['taken'] = 1
    why[x] = 4 if x!=new[0] else 3
    return (old-{y})|{x}
