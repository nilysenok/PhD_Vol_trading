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
    keep = out & live
    new = keep & p.prev
    past = keep & ~new
    o = d['hour_o']
    c = d['hour_c']
    start = s.setdefault('start',np.zeros(len(old),int))
    for j in np.flatnonzero(new):
        start[j] = i
    for j in np.flatnonzero(keep):
        if key=='D':
            continue
        a = start[j]
        b = a
        if key=='C':
            b = np.flatnonzero(fills[:,j]>0)[-1]//9+1
        v = o[b:i,0,j]
        left = c[b-1:i-1,8,j]
        right = c[b:i,8,j]
        if not np.isfinite(v+left+right).all():
            keep[j] = False
            continue
        g = np.round(np.log(v/left),12)
        z = np.round(np.log(right/v),12)
        if key=='C':
            reserve = np.maximum(0,g[:a-b]).sum()
            keep[j] = reserve>0 and np.round(reserve+g[a-b:].sum(),12)>0
        elif a<i:
            if key=='A':
                keep[j] = not (g[-1]<0 and z[-1]<0)
            elif key=='B':
                keep[j] = np.round(z.sum(),12)>0
            elif key=='E':
                keep[j] = np.round(g[-1]+z[-1],12)>=0
            elif key=='F':
                keep[j] = np.round((g+z).sum(),12)>0
    trace[out&~keep] = 4
    trace[new&~keep] = 1
    trace[keep] = 2
    trace[keep&new] = 3
    trace[past&~keep] = 5
    if not p.meeting and not (out&~keep).any():
        return old if out.any() else None
    team = keep | (p.base&live)
    pool = np.flatnonzero(p.base & ~team)
    score = np.where(p.valid,p.x,-np.inf)
    order = np.argsort(-score[pool],kind='stable')
    team[pool[order[:3-team.sum()]]] = True

    return team
