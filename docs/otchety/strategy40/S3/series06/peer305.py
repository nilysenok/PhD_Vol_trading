import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.raw=key
    policy=dict(zip('DEFGIJ','ABCGIJ')).get(key,key)
    return act(d,p,policy,s,old,held,fills,why,trigger,ready)


def direction(d,i,q):
    if d['fresh'][i,q] and d['fresh'][i-1,q]:
        return np.sign(np.round(d['c'][i,q],12)-np.round(d['c'][i-1,q],12))


def trigger(d,p,kind,j,at,held,fills):
    names=set(np.nonzero(held[-1])[0])
    i=p.day-1
    falling={q for q in names if direction(d,i,q)==-1}
    takeall=p.raw in ('D','E','F')
    if len(falling)<2 or j not in falling:
        return
    if kind=='B':
        if names==falling and names.issubset(p.first):
            if takeall or next(q for q in p.first if q in names)!=j:
                return names
        return
    paid=sorted((np.where(fills[:,q]==1)[0].max(),q) for q in falling)
    if kind=='A':
        oldest=paid[0][1]
        if takeall or j==oldest:
            return {oldest}
        return
    below=[q for u,q in paid if np.round(d['hour_o'][divmod(u,9)][q],12)>np.round(d['c'][i,q],12)]
    if len(below)>1 and j in below and (takeall or below[-1]==j):
        return set(below[:below.index(j)])


def ready(d,p,kind,j,at,mark):
    if kind=='C':
        return direction(d,p.day-1,j)==1 and all(direction(d,p.day-1,q) in (-1,0) for q in mark)
    return all(direction(d,p.day-1,q)==1 for q in mark)
