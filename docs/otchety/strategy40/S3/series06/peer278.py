import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def rows(d,t,j,since):
    for hour in range(max(0,since-9*t),9):
        x,y = d['hour_o'][t,hour,j],d['hour_c'][t,hour,j]
        if np.isfinite(x) and np.isfinite(y) and min(x,y)>0:
            yield x,y


def ret(v,u):
    return int(np.rint(np.log(v/u)*1.e12))


def trigger(d,p,kind,j,at,held,fills):
    cost = d['hour_o'][at//9,at%9,j]
    high = 0
    run,steps = 0,0
    up = []
    previous = cost
    for t in range(at//9,p.day):
        end = None
        for x,y in rows(d,t,j,at):
            steps += 1
            g = ret(y,x)
            if g>high:
                high = g
                mark = np.round(y,12),t
                run = 0
            elif g>=0:
                run = -1
            elif run>=0:
                run += 1
            end = y
        if end is not None:
            v = ret(end,previous)
            if v>0:
                up.append(v)
            previous = end
    total = ret(previous,cost)
    if kind=='A' and steps>=2 and 0<total<=high:
        return high,mark[1]
    if kind=='B' and high>0 and run>=2:
        return mark[0]
    if kind=='C' and len(up)==1 and 0<total<up[0]:
        return up[0],cost


def ready(d,p,kind,j,at,mark):
    daily = list(rows(d,p.day-1,j,at))
    if not daily:
        return False
    if kind=='A':
        return p.day-1!=mark[1] and any(ret(y,x)>=mark[0] for x,y in daily)
    if kind=='B':
        return np.round(daily[-1][1],12)>=mark
    return ret(daily[-1][1],mark[1])>mark[0]
