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
    if not s:
        prev = view(d,i-1)
        s.update(monthly=set(old),blocked=set(),grant={j:i-1 for j in old},
                 claim={j:[i-1,False,False] for j in old})
    monthly = d['month'][i-1]!=d['month'][i]
    m = pick(p) if monthly else s['monthly']
    current = p.base
    both = current&m
    if key in ('A','G','C','J','D'):
        s['blocked'] &= current-m
        if monthly:
            s['blocked'] = current-m
            for j in current-m:
                if key in ('G','A') and j in actual:
                    s['blocked'].discard(j)
                if key in ('C','J') and j in old-actual and j in p.first and j in p.passed:
                    grant = s['grant'][j]
                    if not any(z==1 for z in fills[grant*9:,j]):
                        old_rank = view(d,grant)
                        if key=='J' or (j in old_rank.first and p.x[j]>=old_rank.x[j]):
                            s['blocked'].discard(j)
                            why[j] = 5
            for j in s['blocked']:
                why[j] = 1
        elif key in ('G','A'):
            prev = view(d,i-1)
            for j in tuple(s['blocked']):
                for v in m:
                    if {v,j}.issubset(p.first) and p.x[j]>p.x[v]:
                        if key=='G' or ({v,j}.issubset(prev.first) and prev.x[j]<prev.x[v]):
                            s['blocked'].remove(j)
                            why[j] = 2
                            break
    priority = {}
    if key in ('B','I'):
        claims = s['claim']
        for j in set(claims)|both:
            if j in both:
                date = claims[j][0] if j in claims else i
                claims[j] = [date,False,False]
                why[j] = 3
            else:
                held_since,x,y = claims[j]
                x = x or s['monthly']!=m
                y = y or current!=p.prev
                if (x and y) or (key=='I' and (x or y)):
                    del claims[j]
                else:
                    claims[j] = [held_since,x,y]
                    why[j] = 4
        priority = {j:claims[j][0] for j in claims}
    pool = both if key=='F' else ((current|m|set(priority))-s['blocked'])
    ranking = p.first+sorted(pool-set(p.first))
    v = set(sorted(pool,key=lambda j:(priority.get(j,math.inf),ranking.index(j)))[:3])
    s['monthly'] = m
    s['grant'] = {j:s['grant'].get(j,i) for j in v}
    if v!=old:
        return v
