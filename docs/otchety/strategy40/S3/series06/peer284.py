import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from daily3 import view


def middle(d,p,j,start,initial):
    if (j in p.first[:3])==initial or (j in p.passed)==initial:
        return None
    route=[]
    for day in range(p.day-2,start-1,-1):
        f=view(d,day+1)
        if j not in f.first:
            return None
        a,b = j in f.first[:3],j in f.passed
        if a==b:
            if a==initial and route and len(set(route))==1:
                return route[-1]
            return None
        route.append(a)


def trigger(d,p,kind,j,at,held,fills):
    first,h=divmod(at,9)
    if first>=p.day-1 or j not in p.first or j in p.passed:
        return None
    if kind=='B':
        crossed=middle(d,p,j,first,True)
        return None if crossed is None else not crossed
    before=view(d,p.day-1)
    if j in before.first and j in before.passed:
        if kind=='A' and before.x[j]<p.x[j]:
            return 1
        if kind=='C' and np.round(d['hour_o'][first,h,j],12)<np.round(d['c'][p.day-1,j],12):
            return 1


def ready(d,p,kind,j,at,mark):
    if j not in p.first or j not in p.passed:
        return False
    if kind=='B':
        return middle(d,p,j,at//9-1,False)==mark
    if kind=='C':
        return np.round(d['hour_o'].reshape(-1,17)[at,j],12)>np.round(d['c'][p.day-1,j],12)
    prev=view(d,p.day-1)
    return j not in prev.passed and j in prev.first and prev.x[j]<p.x[j]
