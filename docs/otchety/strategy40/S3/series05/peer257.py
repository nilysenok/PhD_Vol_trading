import math
import numpy as np
from daily3 import pick
from daily3 import view

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        s.clear()
        return p.base
    chosen = pick(p)
    if s or len(old)!=3 or len(chosen)<3 or not old.issubset(p.first) or not chosen-old:
        return
    j = min(chosen-old,key=p.first.index)
    k = max(old-chosen,key=p.first.index)
    f = view(d,i-1)
    if j in f.first[:3] or not {j,k}.issubset(f.first):
        return
    if f.x[j]>f.x[k] or p.x[j]<=p.x[k]:
        return
    why[j] = 1
    def ratio(t,v):
        if d['fresh'][t-1,v] and d['fresh'][t,v]:
            return np.round(d['c'][t,v]/d['c'][t-1,v],12)
        return math.nan
    if key not in ('D','F') and not ratio(i-1,j)>1:
        return
    if key in ('G','A'):
        for day in (i-2,i-1):
            peers = [ratio(day,z) for z in old]
            if not all(math.isfinite(x) for x in peers):
                return
            if not ratio(day,j)>max(1.,sorted(peers)[1]):
                return
    elif key in ('I','B'):
        pool = [v for v in range(len(p.x)) if v not in chosen and all(d['fresh'][i-3:i,v])]
        if len(pool)<2:
            return
        best = [max(pool,key=lambda z:ratio(t,z)) for t in (i-2,i-1)]
        if best[0]==best[1] or ratio(i-2,best[0])<=1 or ratio(i-1,best[1])<=1:
            return
    elif key in ('C','J') and not all(ratio(i-1,v)<1 for v in chosen-{j}):
        return
    if key in ('G','I','J') and k in actual:
        why[j] = 4
        return
    team = chosen if key=='D' else old-{k}|{j}
    for v in old-team:
        why[v] = 3
    for v in team-old:
        why[v] = 2
    s['done'] = True
    return team
