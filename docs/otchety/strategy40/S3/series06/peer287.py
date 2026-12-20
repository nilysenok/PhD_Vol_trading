import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.hist = s.setdefault('past',{})
    p.hist[p.day] = frozenset(p.base)
    p.fills,p.held = fills,held
    p.spent = set(s.get('blocks',{}))
    p.old = old
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def trigger(d,p,kind,j,at,held,fills):
    names=set(np.where(fills[at]==1)[0])
    if len(names)!=2 or names&p.spent:
        return None
    z=next(iter(names-{j}))
    i=p.day-1
    if any(z not in group for day,group in p.hist.items() if at//9<=day<=i):
        return None
    active=d['hour_k'][at//9:p.day,:,z].ravel()[at%9:]
    if kind=='A':
        sales=np.where(fills[at:,z]==-1)[0]
        if not d['fresh'][i,j] or not len(sales):
            return None
        u=sales[0]
        if at+u<9*i or not any(p.orders[a+at,z]==-1 and not active[a] for a in range(u)):
            return None
        op=d['hour_o'].reshape(-1,17)
        if np.round(op[at+u,z]/op[at,z],12)>np.round(d['c'][i,j]/op[at,j],12):
            return 1
        return None
    if z not in p.old or not active.all() or not held[at:,z].all():
        return None
    if kind=='C':
        if z not in p.base:
            return p.day*9,p.prev
    elif z in p.base and at<9*i:
        for a in names:
            if not (d['fresh'][i-1,a] and d['fresh'][i,a] and
                    np.round(d['c'][i-1,a],12)>np.round(d['c'][i,a],12)):
                return None
        return np.round(d['c'][i-1,j],12)


def ready(d,p,kind,j,at,mark):
    if kind=='C':
        start,old=mark
        return bool(set(np.where(p.fills[start:]>0)[1])-old)
    t=p.day-1
    if kind=='B':
        return d['fresh'][t,j] and np.round(d['c'][t,j],12)>=mark
    if not all(d['fresh'][t-z,j] for z in range(3)):
        return False
    r=lambda i:np.round(d['c'][i,j]/d['c'][i-1,j],12)
    return r(t)>1 and r(t)>r(t-1)
