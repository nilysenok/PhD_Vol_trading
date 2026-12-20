import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.hist = s.setdefault('past',{})
    p.hist[p.day] = frozenset(p.base)
    p.fills,p.held = fills,held
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def trigger(d,p,kind,j,at,held,fills):
    day=p.day-1
    first=at//9
    if j not in p.prev or p.prev==p.base:
        return None
    if kind=='A' and len(p.prev)==3 and len(p.prev&p.base)==2:
        ref=max([t for t,v in p.hist.items() if j not in v],default=min(p.hist)-1)
        if d['fresh'][day,j] and d['fresh'][ref,j]:
            price=np.round(d['c'][day,j],12)
            past=np.round(d['c'][ref,j],12)
            if price<past and price<np.round(d['hour_o'].reshape(-1,17)[at,j],12):
                return past
    if kind=='B' and len(p.prev)==len(p.base)==3 and p.prev&p.base=={j}:
        return max((np.round(d['c'][i,j],12) for i in range(first,p.day)
                    if d['fresh'][i,j]),default=None)
    if kind=='C' and d['fresh'][day,j]:
        back={z:i for i in range(first,day) for z in p.hist[i] if z in p.base-p.prev}
        if back:
            z=min(back)
            t=back[z]
            if d['fresh'][t,j] and d['fresh'][day,z]:
                if np.round(d['c'][day,j],12)<=np.round(d['c'][t,j],12):
                    return z,day


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if not d['fresh'][t,j]:
        return False
    if kind=='C':
        z,day=mark
        growth=lambda name:np.round(d['c'][t,name]/d['c'][day,name],12)
        return d['fresh'][t,z] and growth(z)<growth(j)
    cp=np.round(d['c'][t,j],12)
    return cp>mark or (cp==mark and kind=='A')
