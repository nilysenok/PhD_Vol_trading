import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from peer271 import seen


def trigger(d,p,kind,j,at,held,fills):
    t=p.day-1
    start,h=divmod(at,9)
    op=lambda i,z:np.round(d['hour_o'][i,z,j],12)
    if kind=='B':
        today=seen(d,t,j,h if start==t else 0)
        if not today:
            return None
        for offset in today:
            point=t*9+offset
            if point<=at or op(t,offset)>=op(start,h) or offset-1 in today:
                continue
            for u in range(point-1,at-1,-1):
                day,slot=divmod(u,9)
                bar=seen(d,day,j,slot)
                if slot in bar:
                    if u+1<point and bar[slot]>op(start,h):
                        return at
                    break
        return None
    obs=seen(d,t,j,0)
    if t==start or len(obs) in (0,9):
        return None
    if kind=='C':
        names=set(np.flatnonzero(held[-1]))
        if len(names)==3 and obs[max(obs)]<op(t,min(obs)):
            if all(len(seen(d,t,z,0))==9 for z in names-{j}):
                return names
        return None
    last=None
    for day in range(start,t+1):
        segment=seen(d,day,j,h if day==start else 0)
        if day<t and day!=start and len(segment) not in (0,9):
            return None
        for x in range(h if day==start else 0,9):
            if day==t and x not in segment:
                return {j} if x<max(obs) and obs[max(obs)]<last else None
            if x in segment:
                last=segment[x]


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if kind=='B':
        best=-np.inf
        for day in range(mark//9,p.day):
            for h,c in seen(d,day,j,mark%9 if day==mark//9 else 0).items():
                if c>best:
                    if day*9+h>=at:
                        return True
                    best=c
        return False
    if at>9*t:
        return False
    for z in mark:
        obs=seen(d,t,z,0)
        if len(obs)!=9 or obs[8]<=np.round(d['hour_o'][t,0,z],12):
            return False
    return True
