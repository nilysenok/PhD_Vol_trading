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
    if s.get('closed'):
        return
    from daily3 import view
    previous = view(d,i-1)
    tentative = s.setdefault('tentative',set())
    active = s.setdefault('active',{})
    fresh = set()
    on = set()
    for j in set(range(17))-old:
        now = d['hour_k'][i-2,8,j]
        edge = None
        for b,z in enumerate(d['hour_k'][i-1,:,j]):
            if not z:
                active.pop(j,None)
            elif not now:
                edge = (i,b)
            now = z
        if now:
            on.add(j)
        passed = j in p.first[:3]
        higher = passed and j in previous.first and p.x[j]>previous.x[j]
        if key in 'AG' and not passed:
            tentative.discard(j)
            active.pop(j,None)
        if edge and now:
            fresh.add(j)
            if key in 'DE' or key in 'AG' and j in tentative or (
                    key in 'BI' and j in p.first[3:] or key in 'CFJ' and higher):
                active[j] = edge
                tentative.discard(j)
                why[j] = 1
        if higher and key in 'AG' and j not in active:
            tentative.add(j)
    u = pick(p)
    possible = u-old-actual
    choices = possible&(on if key=='D' else fresh if key=='E' else set(active))
    if not choices:
        return
    team = set(old)
    if key in 'CJ' or len(old)>=3:
        free = old-actual
        if key in 'CJ':
            free &= set(np.where(fills[-9:]<0)[1])
        else:
            free -= u
        if not free:
            return
        order = p.first+sorted(free-set(p.first))
        gone = max(free,key=order.index)
        team.remove(gone)
        why[gone] = 3
    names = [v for v in p.first if v in choices]
    if key in 'ABCF':
        names.sort(key=active.get)
    who = names[0]
    why[who] = 4 if len(names)>1 else 2
    s['closed'] = True
    return team|{who}
