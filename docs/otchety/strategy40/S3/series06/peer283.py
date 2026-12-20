import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from daily3 import view


def window(d,j,t):
    ix=np.nonzero(d['fresh'][:t+1,j])[0]
    if len(ix)>=127:
        return d['c'][ix[-127:],j]


def trigger(d,p,kind,j,at,held,fills):
    day=p.day-1
    if j not in p.first or day<=at//9:
        return None
    if kind=='C':
        if j in p.first[:3]:
            return None
        last=day
        for t in range(day-1,at//9-1,-1):
            ranks=view(d,t+1)
            if j not in ranks.first:
                return None
            if ranks.first.index(j)>=3:
                break
            last,p=t,ranks
        if last==day or last<=at//9:
            return None
        day=last
    z=window(d,j,day)
    if z is None:
        return None
    prior=view(d,day)
    if j not in prior.first or prior.x[j]>=p.x[j]:
        return None
    peak=max(z[:-1])
    if np.round(peak,12)<=np.round(max(z[1:]),12):
        return None
    if kind=='A':
        return peak if np.round(z[-2],12)>np.round(z[-1],12) else None
    if kind=='B':
        pos=prior.first.index(j)
        if pos and p.first.index(j)==pos:
            return p.first[pos-1],peak
    else:
        bound=np.round(z[-1]/peak,12)
        if sum((p.x[k],-k)>(bound,-j) for k in p.first if k!=j)>=3:
            return bound


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if not d['fresh'][t,j]:
        return False
    cp=d['c'][t,j]
    if kind=='B':
        other,m=mark
        return other in p.first and p.x[other]<np.round(cp/m,12)
    if kind=='C':
        hist=window(d,j,t)
        if hist is None:
            return False
        mark=max(hist[:-1])
    return np.round(cp,12)>np.round(mark,12)
