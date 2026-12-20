import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.hist = s.setdefault('past',{})
    p.hist[p.day] = frozenset(p.base)
    p.fills,p.held = fills,held
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def trigger(d,p,kind,j,at,held,fills):
    names=[q for q,x in enumerate(held[-1]) if x]
    y=p.day-1
    if kind=='C':
        if names==[j] and d['fresh'][y,j] and np.round(d['c'][y,j],12)<np.round(d['hour_o'][divmod(at,9)][j],12):
            return True
        return
    if len(names)!=3 or any(not d['fresh'][day,q] for q in names for day in (y-1,y)):
        return
    def move(q):
        return np.round(np.round(d['c'][y,q],12)/np.round(d['c'][y-1,q],12),12)
    if move(j)>=1 or min(names,key=move)!=j:
        return
    if kind=='A':
        return p.day,[q for q in names if q!=j]
    steady=[q for q in names if move(q)>=1]
    if len(steady)==1:
        return steady[0]


def ready(d,p,kind,j,at,mark):
    if kind=='C':
        return any(q!=j and q in p.hist[(u+1+at)//9] for u,q in zip(*np.nonzero(p.fills[at+1:]==1)))
    if kind=='B':
        down=False
        for sign in p.fills[at+1:,mark]:
            if sign<0:
                down=True
            if sign>0 and down:
                return True
        return False
    start,others=mark
    for q in others:
        order=None
        for u in range(start*9,p.day*9):
            if p.fills[u,q]>0:
                order=None
            if u>at and p.fills[u,q]<0 and order is not None:
                day,h=divmod(order,9)
                if q in p.hist[day] and q in p.hist[u//9] and not d['hour_k'][day,h,q]:
                    return True
            if p.orders[u,q]<0:
                order=u
    return False
