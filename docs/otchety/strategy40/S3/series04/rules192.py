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
    if key!='D':
        for j in np.flatnonzero(new):
            t = np.flatnonzero(fills[:,j]>0)[-1]
            price = d['hour_o'][t//9,t%9,j]
            keep[j] = d['fresh'][i-1,j] and np.round(d['c'][i-1,j],12)>np.round(price,12)
    on = d['hour_k'][i-1]
    ok = np.isfinite(d['hour_o'][i-1])
    if key=='A':
        peer = s.setdefault('peer',np.full(len(old),-1))
        seen = (on&ok).any(0)
        keep[past&(peer>=0)&seen[peer]] = False
        peer[~keep|new] = -1
    elif key=='B':
        before = np.vstack((d['hour_k'][i-2,8],on[:-1]))
        if (p.prev&(~before&on&ok).any(0)).any():
            keep[past] = False
    elif key in 'CF':
        need = p.base if key=='F' else p.base&on[8]&ok[8]
        excess = max(0,int(keep.sum()+need.sum()-3))
        keep[np.flatnonzero(past)[:excess]] = False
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
    if key=='A':
        vacancy = p.base&~team
        vacancy[peer[peer>=0]] = False
        for j,z in zip(np.flatnonzero(new&keep),np.flatnonzero(vacancy)):
            peer[j] = z
    return team
