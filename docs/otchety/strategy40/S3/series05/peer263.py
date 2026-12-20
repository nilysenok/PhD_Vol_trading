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
        newcomers = [j for j in p.first if j in p.base-old]
        if not newcomers:
            return p.base
        first = newcomers.pop(0)
        why[first] = 1
        owners = old-p.base
        positions = owners&actual
        advance = key=='D' or (key in ('B','I') and not positions)
        if key=='A':
            y = view(d,i-1)
            advance = not any(z in p.first and {z,first}.issubset(y.first) and
                              y.x[z]>=y.x[first] and p.x[z]<p.x[first] for z in owners)
        if advance:
            why[newcomers] = 4
            return p.base
        why[newcomers] = 2
        s.update(leader=first,queue=newcomers,unpaid=positions)
        if key in ('C','J'):
            day = i-1
            if key=='C':
                for n in range(i-2,-1,-1):
                    if not d['fresh'][n,first] or d['c'][n,first]>=d['c'][n+1,first]:
                        break
                    day = n
            s['prices'] = {j:d['c'][day,j] for j in newcomers if d['fresh'][day,j]}
        return (p.base&old)|{first}
    if not s.get('queue'):
        return
    approved = set()
    if key=='F' or (key in ('G','A') and 1 in fills[-9:,s['leader']]):
        approved.update(s['queue'])
    if key in ('B','I'):
        for _,v in np.argwhere(fills[-9:]<0):
            if v in s['unpaid']:
                s['unpaid'].remove(v)
                if key=='I':
                    approved.update(s['queue'])
                elif len(approved)<len(s['queue']):
                    approved.add(s['queue'][len(approved)])
    if key in ('J','C'):
        for j in s['queue']:
            if j in s['prices'] and d['fresh'][i-1,j] and d['c'][i-1,j]>=s['prices'][j]:
                approved.add(j)
    if approved:
        for v in approved:
            why[v] = 3
            s['queue'].remove(v)
        return old|approved
