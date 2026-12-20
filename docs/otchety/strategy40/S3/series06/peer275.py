import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def ends(d,t,j):
    a,b = d['hour_o'][t,0,j],d['hour_c'][t,8,j]
    if np.isfinite(a) and np.isfinite(b) and min(a,b)>0:
        return np.round(a,12),np.round(b,12)


def trigger(d,p,kind,j,at,held,fills):
    first = at//9
    today = p.day-1
    if today==first:
        return None
    count = 0
    start = first if kind=='C' else today-1
    for t in range(start+1,today+1):
        a,b = ends(d,t-1,j),ends(d,t,j)
        if a is None or b is None:
            continue
        paid = a[0] if first!=t-1 else np.round(d['hour_o'][first,at%9,j],12)
        if kind=='A' and b[0]<paid and a[1]>paid:
            return a[1]
        if kind=='B' and b[0]>a[1] and b[1]<a[1]:
            return a[1]
        if kind=='C' and a[1]>b[0]>b[1]:
            count += 1
            if count==2 and t==today:
                return a[1]


def ready(d,p,kind,j,at,mark):
    t = p.day-1
    if kind=='A':
        v = d['hour_c'][t,8,j]
        return np.isfinite(v) and np.round(v,12)>mark
    a,b = ends(d,t-1,j),ends(d,t,j)
    if at//9>=t or a is None or b is None:
        return False
    if kind=='C':
        return b[1]>a[1] and (b[0]<a[1] or b[0]>b[1])
    return a[1]<b[0]
