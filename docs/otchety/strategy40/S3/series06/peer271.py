import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def seen(d,i,j,start):
    return {h:np.round(d['hour_c'][i,h,j],12) for h in range(start,9)
            if all(np.isfinite(v) and v>0 for v in
                   (d['hour_o'][i,h,j],d['hour_c'][i,h,j]))}


def trigger(d,p,kind,j,at,held,fills):
    t = p.day-1
    if at<9*t:
        return None
    path = list(seen(d,t,j,at-9*t).values())
    entry = np.round(d['hour_o'][t,at-9*t,j],12)
    if not path:
        return None
    if kind=='A' and max(path)<entry:
        return True
    if len(path)>1:
        if kind=='B' and path[1]<path[0]<entry:
            return True
        if kind=='C' and path[-1]<entry<path[0]:
            return True


def ready(d,p,kind,j,at,mark):
    t = p.day-1
    sold = np.round(d['hour_o'][at//9,at%9,j],12)
    q = seen(d,t,j,max(0,at-9*t))
    if kind=='A':
        return len(q)==9 and min(q.values())>sold
    if kind=='C':
        return 0 in q and 8 in q and np.round(d['hour_o'][t,0,j],12)<q[0]<q[8]
    return any(h-1 in q and sold<q[h-1]<q[h] for h in q)
