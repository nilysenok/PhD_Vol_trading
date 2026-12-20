import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from peer271 import seen


def ticks(x,y):
    return int(np.rint(np.log(x/y)*1.e12))


def trigger(d,p,kind,j,at,held,fills):
    t = p.day-1
    step = 10**9
    if not d['fresh'][t,j]:
        return None
    price = d['hour_o'][at//9,at%9,j]
    peak,tail = 0,0
    for v in range(at//9,t):
        if d['fresh'][v,j]:
            tail = ticks(d['c'][v,j],price)
            peak = max(peak,tail)
    x = ticks(d['c'][t,j],price)
    if peak<=step:
        return None
    if kind=='B' and tail>step and x<=step:
        return x,price
    if kind=='A' and x>=0 and x<=step:
        return x,price
    if kind=='C' and peak<x<peak+step:
        return x,price


def ready(d,p,kind,j,at,mark):
    h,price = mark
    step = 10**9
    t = p.day-1
    if kind=='B':
        q = seen(d,t,j,max(0,at-9*t))
        return len(q)==9 and min(ticks(v,price) for v in q.values())>step
    if not d['fresh'][t,j]:
        return False
    current = ticks(d['c'][t,j],price)
    sold = ticks(d['hour_o'][at//9,at%9,j],price)
    if kind=='A':
        return current>2*step and current-sold>step
    return current-h>step+(h-sold if sold<h else 0)
