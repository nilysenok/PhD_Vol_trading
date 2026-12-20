import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from daily3 import view


def trigger(d,p,kind,j,at,held,fills):
    day=p.day-1
    if at//9>=day or j not in p.first:
        return None
    prev=view(d,day).first
    if j not in prev:
        return None
    if kind=='A':
        return 1 if j in prev[:3] and j not in p.first[:3] else None
    if kind=='B':
        if p.first.index(j)==prev.index(j)+2:
            rivals=[z for z in prev if prev.index(z)>prev.index(j)
                    and z in p.first and p.first.index(z)<p.first.index(j)]
            if len(rivals)==2:
                return rivals
    elif np.round(d['c'][day,j],12)>np.round(d['c'][day-1,j],12):
        rivals=[z for z in range(17) if z!=j and held[-1,z]]
        if rivals and all(z in p.first and p.x[z]>p.x[j] for z in rivals):
            return rivals


def ready(d,p,kind,j,at,mark):
    if kind=='A':
        return j in p.first[:3]
    if j not in p.first or any(z not in p.first or p.x[j]<=p.x[z] for z in mark):
        return False
    if kind=='B':
        return True
    q=view(d,p.day-1)
    if any(z not in q.first for z in [j]+mark):
        return False
    gap=lambda r:min(int(round(r.x[j]*1e12))-int(round(r.x[z]*1e12)) for z in mark)
    return gap(p)>gap(q)
