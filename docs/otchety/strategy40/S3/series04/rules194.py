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
    if key=='A':
        if h.sum()==3 and not (old&~h).any():
            keep[past] = False
    elif key=='E':
        if old.sum()==3:
            keep[past] = False
    elif key=='B':
        role = s.setdefault('role',np.full(len(old),-1))
        role[~past] = -1
        if ((fills[-9:]>0)&p.prev).any():
            release = past&(role>=0)
            keep[release] = False
            role[release] = -1
        unused = old&p.prev&~held[-9:].astype(bool).any(0)
        unused[role[role>=0]] = False
        for j,u in zip(np.flatnonzero(keep&(role<0)),np.flatnonzero(unused)):
            role[j] = u
    elif key in 'CF':
        clock = s.setdefault('clock',np.zeros((len(old),len(old)),int))
        clock[~past] = 0
        before = np.vstack((d['hour_k'][i-2,8],d['hour_k'][i-1,:8]))
        valid = np.isfinite(d['hour_o'][i-1])
        changes = d['hour_k'][i-1]&~before&valid&p.prev
        if key=='C':
            changes &= ~old
        for hour,j in zip(*np.where(changes)):
            clock[past&(clock[:,j]==0),j] = (i-1)*9+hour
        keep[np.count_nonzero(clock,axis=1)>=2] = False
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
