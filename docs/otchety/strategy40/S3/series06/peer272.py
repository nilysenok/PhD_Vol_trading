import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from peer271 import seen


def trigger(d,p,kind,j,at,held,fills):
    i = p.day-1
    if at//9+1!=i:
        return None
    a = list(seen(d,i-1,j,at%9).values())
    b = list(seen(d,i,j,0).values())
    if not a or len(b)!=9:
        return None
    if kind=='C':
        high = max(b)
        if b.index(high) in range(1,7) and b[-1]<b[-2]<b[-3]:
            return high
    elif kind=='A':
        start = np.round(d['hour_o'][i,0,j],12)
        if b[-1]<start and a[-1]>b[-1]:
            return start if start>a[-1] else a[-1]
    elif all(min(a)<=price<=max(a) for price in b):
        return max(a)


def ready(d,p,kind,j,at,mark):
    t = p.day-1
    if not d['fresh'][t,j]:
        return False
    close = np.round(d['c'][t,j],12)
    return close>mark or (kind=='A' and close==mark)
