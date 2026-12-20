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
        if s:
            v = s['new']
            why[v] = 4 if v in p.base else 5
        s.clear()
        return p.base
    if s.get('ended'):
        return
    active = pick(p)
    if s:
        j,k = s['new'],s['former']
        if key in ('A','G'):
            cancel = j in p.first and j not in active
        elif key in ('B','I'):
            closes = d['c'][s['date']:i,j][d['fresh'][s['date']:i,j]]
            cancel = d['fresh'][i-1,j] and any(x>s['threshold'] for x in closes)
            cancel = cancel and d['c'][i-1,j]<=s['threshold']
        elif key in ('C','J'):
            before = view(d,i-1)
            cancel = i>=s['date']+2 and all({j,k}.issubset(w.first) and w.x[j]<w.x[k]
                                            for w in (before,p))
        else:
            cancel = False
        if cancel:
            why[j] = 3
            s['ended'] = True
            return p.base
        return
    prev = view(d,i-1)
    forced = key in ('C','F','J')
    sellers = [v for v in reversed(p.first) if v in old-active and
               (not forced or v in p.active-actual)]
    k = None
    if forced or len(old)>=3:
        if not sellers:
            return
        k = sellers[0]
    for j in p.first:
        if j not in active-old-actual or j not in prev.first:
            continue
        if key in ('D','A'):
            enter = prev.x[j]<1 and p.x[j]==1
        elif key in ('E','B'):
            enter = j in prev.first[:3] and j not in prev.passed
        elif key in ('F','C'):
            enter = {j,k}.issubset(prev.price) and {j,k}.issubset(p.price)
            enter = enter and prev.x[j]<prev.x[k] and prev.y[j]<prev.y[k]
            enter = enter and p.x[j]>p.x[k] and p.y[j]>p.y[k]
        else:
            enter = j not in pick(prev)
        if enter:
            s.update(new=j,former=k,date=i,threshold=d['c'][i-1,j])
            why[j] = 1
            if k is not None:
                why[k] = 2
            return (old-{k})|{j}
