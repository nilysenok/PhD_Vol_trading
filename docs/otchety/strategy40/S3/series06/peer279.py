import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from peer278 import rows


def outside(d,p,j,at,down):
    y = p.day-1
    if y<=at//9:
        return False
    past = [np.round(v,12) for t in range(at//9,y) for _,v in rows(d,t,j,at)]
    now = [np.round(v,12) for _,v in rows(d,y,j,at)]
    if not past or not now:
        return False
    top,bottom = max(now),min(now)
    if top>max(past) and bottom<min(past):
        return (now.index(top)<now.index(bottom))==down
    return False


def trigger(d,p,kind,j,at,held,fills):
    if kind=='C':
        return True if outside(d,p,j,at,True) else None
    y = p.day-1
    if at//9+2>y:
        return None
    seq = [np.round(d['c'][t,j],12) for t in (y,y-1,y-2) if d['fresh'][t,j]]
    if len(seq)==3:
        if kind=='A' and seq[1]>seq[2] and seq[0]<seq[2]:
            return seq[1]
        if kind=='B' and seq[2]>seq[0] and seq[1]<seq[0]:
            return seq[2]


def ready(d,p,kind,j,at,mark):
    if kind=='C':
        return outside(d,p,j,at,False)
    i = p.day-1
    return d['fresh'][i,j] and mark<np.round(d['c'][i,j],12)
