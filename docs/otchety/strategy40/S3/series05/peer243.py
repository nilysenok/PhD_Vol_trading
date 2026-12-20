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
    for j in list(s):
        if j not in old:
            del s[j]
    kept = set()
    lost = old-p.base
    for j in old:
        submitted,attempted,paid = s.get(j,(False,False,False))
        for u in range(len(fills)-9,len(fills)):
            if p.orders[u,j]>0:
                submitted = True
            if p.expired[u,j] or p.denied[u,j] or fills[u,j]==1:
                attempted = True
            if fills[u,j]==1:
                paid = True
        s[j] = submitted,attempted,paid
        if j not in lost or j in actual:
            continue
        allowed = not attempted
        if key=='D':
            allowed = not paid
        elif key=='E':
            allowed = not submitted
        elif key in 'BI':
            close = j in p.first[:3]
            if key=='B':
                close |= j in view(d,i-1).first[:4]
            allowed &= close
        elif key in 'CF' and j in p.prev:
            allowed &= (j in p.pending)==(key=='C')
        elif key=='J':
            allowed &= j in p.pending
        elif key=='G' and p.meeting and j not in p.prev:
            allowed = False
        if allowed:
            kept.add(j)
    if not p.meeting and lost==kept:
        return
    for j in lost:
        why[j] = 2 if j not in kept else 3 if j in p.pending else 1
    pool = [j for j in p.first if j in p.base]+sorted(p.base-set(p.first))
    if not p.meeting:
        pool.sort(key=lambda j:j not in old)
    team = kept|set(pool[:3-len(kept)])
    for j in old-team:
        s.pop(j,None)
    return team
