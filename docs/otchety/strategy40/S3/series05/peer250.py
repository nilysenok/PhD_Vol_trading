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
    if s.get('filled'):
        return
    pool = pick(p)
    past = s.setdefault('paused',set())
    past.intersection_update(pool)
    for j in [v for v in p.first if v in pool-old]:
        if key!='D':
            if not d['fresh'][i-2,j]:
                continue
            history = np.where(d['fresh'][:i-2,j])[0]
            if len(history)<63:
                continue
            def step(a,b):
                return d['c'][b,j]/d['c'][a,j]-1,np.expm1(d['rf'][b]-d['rf'][a])
            a,b = step(history[-63],i-2)
            c,e = step(history[-62],i-1)
            rise = np.round(c-a,12)
            change = np.round(e-b,12)
            if key in 'IB':
                if j not in past or rise<=0 or key=='B' and change<=0:
                    if a<=b and (rise<0<change or change<0<rise):
                        past.add(j)
                        why[j] = 1
                    continue
            elif a>b and key!='F':
                continue
            if key in 'AG':
                blocks = [d['hour_k'][i-2,8,j],*d['hour_k'][i-1,:,j]]
                if not blocks[-1] or key=='A' and all(blocks):
                    continue
            if key in 'CFJ' and (rise<=0 or key!='J' and c<=b):
                continue
        team = set(old)
        if len(team)>2:
            order = p.first+sorted(team-set(p.first))
            k = next(x for x in reversed(order) if x in team-pool)
            team.remove(k)
            why[k] = 3
        team.add(j)
        why[j] = 2
        s['filled'] = True
        return team
