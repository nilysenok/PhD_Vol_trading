import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def scores(d,day,j,base=None):
    if not all(d['fresh'][day]):
        return None
    if base is None:
        if not all(d['fresh'][day-1]):
            return None
        base=d['c'][day-1]
    obs=d['c'][day]/base
    return np.round(obs[j],12),np.round(sorted(obs)[8],12)


def trigger(d,p,kind,j,at,held,fills):
    day=p.day-1
    start,h=divmod(at,9)
    if day<=start:
        return None
    if kind=='B':
        op=d['hour_o'][start,h]
        if not all(np.isfinite(op)) or not all(op>0) or not all(np.isfinite(d['hour_c'][start,h])):
            return None
        a,b=[scores(d,x,j,op) for x in (day-1,day)]
        if a and b and a[1]<=1<b[1] and a[0]<1 and b[0]<1:
            return at
        return None
    last=scores(d,day,j)
    if day-start<2 or not last or last[1]<=1:
        return None
    if kind=='A' and last[0]<1:
        prior=[v[1] for v in (scores(d,x,j) for x in range(start+1,day)) if v]
        if prior and max(prior)<last[1]:
            return 1
    if kind=='C' and last[0]<last[1]:
        prev=scores(d,day-1,j)
        if prev and prev[0]>prev[1]:
            high=np.round(d['c'][day-1,j],12)
            if all(high>np.round(d['c'][t,j],12) for t in range(start,day-1) if d['fresh'][t,j]):
                return 1


def ready(d,p,kind,j,at,mark):
    base=d['hour_o'].reshape(-1,17)[mark] if kind=='B' else None
    pair=scores(d,p.day-1,j,base)
    if not pair:
        return False
    a,b=pair
    if kind=='B':
        return a>1 and b>1
    return 1<b<a if kind=='A' else a>1 and b<1
