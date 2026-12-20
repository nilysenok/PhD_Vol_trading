import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from peer271 import seen


def edge(d,t,j,win):
    values=seen(d,t,j,0)
    for h in (0,8):
        if h not in values:
            return False
        ref=np.round(d['hour_o'][t,h,j],12)
        if (values[h]<=ref if win else values[h]>=ref):
            return False
    return True


def pair(d,t,j):
    a=seen(d,t-1,j,0)
    if 8 in a and 0 in seen(d,t,j,0):
        return np.round(d['hour_o'][t,0,j],12),a[8]


def trigger(d,p,kind,j,at,held,fills):
    day=p.day-1
    if d['week'][day-1]>=d['week'][day] or at>=9*day:
        return None
    if kind=='C':
        return 1 if edge(d,day,j,False) else None
    values=pair(d,day,j)
    if values:
        op,c=values
        if kind=='A':
            paid=np.round(d['hour_o'].reshape(-1,17)[at,j],12)
            if op<=paid<c:
                return c
        elif op<c and d['fresh'][day,j]:
            end=np.round(d['c'][day,j],12)
            before=[np.round(d['c'][v,j],12) for v in range(at//9,day) if d['fresh'][v,j]]
            if before and end>=op and all(q>end for q in before):
                return 1


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if kind=='A':
        return d['fresh'][t,j] and mark<=np.round(d['c'][t,j],12)
    if kind=='C':
        return t*9>=at and edge(d,t,j,True)
    result=pair(d,t,j)
    return result is not None and t*9>at and result[0]>result[1]
