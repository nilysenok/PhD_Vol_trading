import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.days=s.setdefault('days',{})
    if p.init or p.meeting:
        p.days[p.day]=frozenset(p.base)
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def trigger(d,p,kind,j,at,held,fills):
    t=p.day-1
    if at>=9*t or d['month'][t]<=d['month'][t-1]:
        return None
    assigned=max(v for v in p.days if v<t)
    if j not in p.days[assigned] or j not in p.prev:
        return None
    if kind=='A':
        if j in p.first and j not in set(p.first[:3])&p.passed:
            return 1
        return None
    if not d['fresh'][t,j] or not d['fresh'][t-1,j]:
        return None
    c=lambda i:np.round(d['c'][i,j],12)
    if kind=='C':
        if d['fresh'][assigned-1,j] and c(t)<c(assigned-1):
            return c(t-1),c(assigned-1)
    elif c(t)<=np.round(d['hour_o'].reshape(-1,17)[at,j],12)<c(t-1):
        return c(t-1)


def ready(d,p,kind,j,at,mark):
    if kind=='A':
        return j in p.passed and j in p.first[:3]
    if not d['fresh'][p.day-1,j]:
        return False
    v=np.round(d['c'][p.day-1,j],12)
    return v>=mark if kind=='B' else all(x<v for x in mark)
