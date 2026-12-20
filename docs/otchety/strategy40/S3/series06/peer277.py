import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from peer271 import seen


def valid(v):
    return v if np.isfinite(v) and v>0 else None


def pair(d,t,j):
    prev = valid(d['hour_c'][t-1,-1,j])
    x = valid(d['hour_o'][t,0,j])
    y = valid(d['hour_c'][t,-1,j])
    if None not in (prev,x,y) and np.round(x,12)>np.round(prev,12):
        return np.round(x,12),np.round(y,12)


def trigger(d,p,kind,j,at,held,fills):
    i = p.day-1
    b = at//9
    now = pair(d,i,j)
    if b>=i or now is None:
        return None
    first,last = now
    if kind=='A':
        prices = seen(d,i,j,0)
        if len(prices)==9 and max(prices.values())<first:
            return first
    elif kind=='B':
        if i>b+1 and last<first:
            earlier = pair(d,i-1,j)
            if earlier and earlier[0]>earlier[1]:
                return True
    else:
        ceiling = 0
        for day in range(b,i):
            opening = valid(d['hour_o'][day,at%9 if b==day else 0,j])
            if opening and np.round(opening,12)>=first:
                return None
            previous = valid(d['hour_c'][day,8,j])
            if previous:
                ceiling = max(ceiling,np.round(previous,12))
        if last<=ceiling:
            return first,ceiling


def ready(d,p,kind,j,at,mark):
    t = p.day-1
    if kind=='B':
        today = pair(d,t,j)
        return at//9<t and today is not None and today[1]>today[0]
    c = valid(d['hour_c'][t,-1,j])
    if c:
        return np.round(c,12)>(mark if kind=='A' else max(mark))
    return False
