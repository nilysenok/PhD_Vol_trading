import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    live = h & old & d['hour_k'][i-1,8]
    out = old & ~p.base
    opening = d['hour_o'].reshape(-1,len(old))
    anchor = s.setdefault('anchor',np.zeros(len(old)))
    price = s.setdefault('price',np.zeros(len(old)))
    new = out & live & p.prev
    for j in np.flatnonzero(new):
        price[j] = np.round(opening[np.flatnonzero(fills[:,j]>0)[-1],j],12)
    c = d['c'][i-1].round(12)
    anchor[new] = c[new]
    keep = out & live
    if key!='D':
        keep &= d['fresh'][i-1]
        if key=='B':
            keep &= c>=anchor
        elif key=='C':
            keep &= (anchor>price)&(2*c>anchor+price)
        else:
            keep &= c>price
    trace[new] = 1
    trace[keep] = 2
    trace[keep&new] = 3
    trace[out&~keep&~new] = 4
    blocked = s.setdefault('blocked',np.zeros_like(old))
    if key=='F':
        blocked |= p.prev & (fills[-9:]<0).any(0)
        if p.meeting:
            blocked[:] = False
        trace[blocked&~h] = 5
    present = p.base & old & (~blocked|h)
    if not p.meeting and (key=='E' or not (out&~keep).any()):
        change = keep|present
        return change if out.any() or (old!=change).any() else None
    team = keep | (p.base&live)
    pool = np.flatnonzero(p.base & ~team & (~blocked|h))
    score = np.where(p.valid,p.x,-np.inf)
    order = np.argsort(-score[pool],kind='stable')
    team[pool[order[:3-team.sum()]]] = True
    return team
