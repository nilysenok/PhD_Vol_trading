import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def triple(d,t,j):
    a = d['hour_c'][t-1,8,j]
    b,c = d['hour_o'][t,0,j],d['hour_c'][t,8,j]
    if min(a,b,c)>0 and all(np.isfinite(v) for v in (a,b,c)):
        return np.round(a,12),np.round(b,12),np.round(c,12)


def trigger(d,p,kind,j,at,held,fills):
    start,h = divmod(at,9)
    last = p.day-1
    if kind=='C':
        q = triple(d,last,j)
        if q and start<last:
            prev,op,end = q
            if end>op and end<prev and prev<np.round(d['hour_o'][start,h,j],12):
                return True
        return None
    def close(t):
        return np.round(d['c'][t,j],12)
    if last-start<4:
        return None
    if kind=='A':
        found = []
        for t in range(start+1,last):
            if all(d['fresh'][t-1:t+2,j]) and close(t)>max(close(t+1),close(t-1)):
                found.append(close(t))
                if len(found)==2:
                    return found[0] if t+1==last and found[1]<found[0] else None
    elif all(d['fresh'][last-4:last+1,j]):
        x,y,z,w,v = [close(t) for t in range(last-4,last+1)]
        if x>y>z and x>w>z and v<z:
            return w


def ready(d,p,kind,j,at,mark):
    if kind!='C':
        return d['fresh'][p.day-1,j] and mark<np.round(d['c'][p.day-1,j],12)
    count = 0
    for t in range(at//9+1,p.day):
        values = triple(d,t,j)
        if values and values[1]<values[0]<values[2]:
            count += 1
    return count>1
