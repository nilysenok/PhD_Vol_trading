import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.hist = s.setdefault('past',{})
    p.hist[p.day] = frozenset(p.base)
    p.fills,p.held = fills,held
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def move(d,t,j):
    if d['fresh'][t,j] and d['fresh'][t-1,j]:
        return np.round(d['c'][t,j],12)-np.round(d['c'][t-1,j],12)
    return 0


def trigger(d,p,kind,j,at,held,fills):
    others=set(np.flatnonzero(held[-1]))-{j}
    t=p.day-1
    if len(others)!=(1 if kind=='B' else 2) or not others<=p.base:
        return None
    times={z:fills.shape[0]-1-np.argmax(fills[::-1,z]>0) for z in others|{j}}
    if any(not d['fresh'][t,z] for z in times):
        return None
    when=max(times.values())
    if kind=='B':
        rival=next(iter(others))
        if when<t*9 and move(d,t,j)<0<move(d,t,rival):
            return rival
    elif kind=='A':
        prices={}
        for z in times:
            op=d['hour_o'].reshape(-1,17)[when,z]
            cp=d['hour_c'].reshape(-1,17)[when,z]
            if not (np.isfinite(op) and np.isfinite(cp) and op>0):
                return None
            prices[z]=op
        g=lambda z:np.round(d['c'][t,z]/prices[z],12)
        if all(g(j)<g(z) for z in others):
            return prices
    elif all(times[z]<at for z in others):
        op={z:np.round(d['hour_o'].reshape(-1,17)[a,z],12) for z,a in times.items()}
        if np.round(d['c'][t,j],12)<op[j] and all(np.round(d['c'][t,z],12)>op[z] for z in others):
            return others,p.day,op[j]


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if kind=='B':
        return min(move(d,t,j),move(d,t,mark))>0
    if kind=='A':
        gains={z:np.round(d['c'][t,z]/op,12) for z,op in mark.items() if d['fresh'][t,z]}
        return len(gains)==3 and any(gains[z]<gains[j] for z in gains)
    other,day,level=mark
    if not d['fresh'][t,j] or np.round(d['c'][t,j],12)<=level:
        return False
    return all(other<=v for i,v in p.hist.items() if i>=day)
