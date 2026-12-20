import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.hist = s.setdefault('days',{})
    p.hist[p.day] = p.base.copy()
    p.fills,p.held = fills,held
    p.spent = set(s.get('breaks',{}))
    p.old = old
    return apply(d,p,key,s.setdefault('breaks',{}),old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    pair=np.flatnonzero(fills[buy]>0)
    if len(pair)!=2 or p.spent.intersection(pair):
        return None
    other=pair[pair!=j][0]
    t,h=divmod(buy,9)
    i=p.day-1
    if not all(p.hist[x][other] for x in range(t,p.day)):
        return None
    k=d['hour_k'][:p.day].reshape(-1,17)
    if key=='A':
        times=np.flatnonzero(fills[buy:,other]<0)+buy
        if not len(times) or times[0]//9!=i or not d['fresh'][i,j]:
            return None
        sell=times[0]
        if not ((p.orders[buy:sell,other]<0)&~k[buy:sell,other]).any():
            return None
        val=d['hour_o'][i,sell%9,other]/d['hour_o'][t,h,other]
        if (d['c'][i,j]/d['hour_o'][t,h,j]).round(12)<val.round(12):
            return True
        return None
    if (not p.old[other] or not held[-1,other] or fills[buy+1:,other].any()
            or not k[buy:,other].all()):
        return None
    if key=='C':
        return (p.day,~p.prev) if not p.base[other] else None
    if p.base[other] and t<i and d['fresh'][i-1:i+1,pair].all():
        if (np.diff(d['c'][i-1:i+1,pair].round(12),axis=0)<0).all():
            return d['c'][i-1,j].round(12)


def recover(d,p,key,j,sale,level):
    if key=='C':
        start,new=level
        return (p.fills[start*9:,new]>0).any()
    i=p.day-1
    if key=='B':
        return d['fresh'][i,j] and d['c'][i,j].round(12)>=level
    if d['fresh'][i-2:i+1,j].all():
        v=d['c'][i-2:i+1,j]
        a,b=(v[1:]/v[:-1]).round(12)
        return b>max(a,1)
    return False
