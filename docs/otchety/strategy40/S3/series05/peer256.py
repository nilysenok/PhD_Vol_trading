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
        team = set(p.base)
        missing = [v for v in p.first[:3] if v not in p.passed]
        if len(p.first)<3 or not missing or key=='D':
            return team
        reserves = set(p.first[3:])
        available = [v for v in p.first if v in reserves&p.passed]
        if key in ('E','F'):
            for v in available:
                if len(team)>=3:
                    break
                why[v] = 2
                team.add(v)
                if key=='F':
                    break
        elif key in ('A','G'):
            if p.first[2] in missing and available:
                s['watch'] = available[0]
        else:
            s.update(watch=missing[0],choices=reserves)
        if s:
            why[s['watch']] = 1
        return team
    if 'watch' not in s:
        return
    v = s['watch']
    if key in ('C','J'):
        yesterday = view(d,i-1)
        if v not in yesterday.price or v not in p.price:
            return
        for j in p.price:
            if j in s['choices']&p.passed and j in yesterday.price:
                if yesterday.x[j]<yesterday.x[v] and p.x[j]>p.x[v]:
                    if key=='J' or yesterday.y[j]<yesterday.y[v] and p.y[j]>p.y[v]:
                        v = j
                        break
        else:
            return
    else:
        if v not in p.first or v not in p.passed:
            return
        if key=='A':
            ahead = 0
            for t in range(i-2,-1,-1):
                if d['fresh'][t,v]:
                    if d['c'][t,v]>=d['c'][i-1,v]:
                        return
                    ahead += 1
                    if ahead==125:
                        break
            if ahead!=125:
                return
        if key=='G' and p.x[v]!=1.:
            return
        if key=='I' and v not in pick(p):
            s.clear()
            why[v] = 3
            return
    why[v] = 2
    s.clear()
    return old|{v}
