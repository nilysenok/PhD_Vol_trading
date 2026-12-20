import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.hist = s.setdefault('days',{})
    p.hist[p.day] = p.base.copy()
    p.fills,p.held = fills,held
    return apply(d,p,key,s.setdefault('breaks',{}),old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t,h=divmod(buy,9)
    lost=np.sum(p.prev&~p.base)
    new=np.flatnonzero(p.base&~p.prev)
    if not p.prev[j]:
        return None
    if key=='A':
        if lost!=1 or p.prev.sum()!=3:
            return None
        start=p.day
        while start-1 in p.hist and p.hist[start-1][j]:
            start-=1
        if d['fresh'][start-1,j] and d['fresh'][i,j]:
            price=d['c'][start-1,j].round(12)
            if d['c'][i,j].round(12)<min(price,d['hour_o'][t,h,j].round(12)):
                return price
    elif key=='B':
        if lost==2 and len(new)==2:
            values=d['c'][t:p.day,j][d['fresh'][t:p.day,j]]
            if len(values):
                return values.max().round(12)
    else:
        for z in new:
            last=next((x for x in range(i-1,t-1,-1) if p.hist[x][z]),None)
            if last is None:
                continue
            if (d['fresh'][last,j] and d['fresh'][i,[j,z]].all() and
                    d['c'][i,j].round(12)<=d['c'][last,j].round(12)):
                return z,d['c'][i,[j,z]]
            return None


def recover(d,p,key,j,sale,level):
    t=p.day-1
    if not d['fresh'][t,j]:
        return False
    if key=='C':
        z,prices=level
        a,b=(d['c'][t,[j,z]]/prices).round(12)
        return d['fresh'][t,z] and a>b
    c=d['c'][t,j].round(12)
    return c>=level if key=='A' else c>level
