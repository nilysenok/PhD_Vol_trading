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
    n=s.setdefault('opened',np.zeros(len(old),int))
    n[~old]=0
    n+=(fills[-9:]>0).sum(0)
    if key!='D' and new.any():
        keep[new]=False
        pool=np.flatnonzero(new)
        if key=='E':
            keep[pool[0]]=True
        elif key in 'AB':
            times=np.array([np.flatnonzero(fills[:,j]>0)[-1] for j in pool])
            if key=='A':
                keep[pool[times.argmin()]]=True
            else:
                solo=(fills[times]>0).sum(1)==1
                if solo.any():
                    keep[pool[solo][times[solo].argmax()]]=True
        else:
            single=pool[n[pool]==1]
            if len(single)==1:
                keep[single[0] if key=='C' else pool[0]]=True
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
