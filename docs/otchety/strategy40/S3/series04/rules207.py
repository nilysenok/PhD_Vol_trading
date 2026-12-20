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
        keep &= d['fresh'][i-1]
        for j in np.flatnonzero(keep):
            b=np.flatnonzero(fills[:,j]>0)[-1]
            paid=np.round(d['hour_o'][b//9,b%9,j],12)
            if key=='E':
                keep[j]=d['c'][i-1,j].round(12)>paid
                continue
            prices=d['hour_c'][:i,:,j].ravel()[b:]
            xs=np.r_[paid,prices[np.isfinite(prices)].round(12)]
            steps=np.rint(np.log(xs[1:]/xs[:-1])*1.e10).astype(np.int64)
            cut=np.argmax(steps)
            if key=='A':
                keep[j]=steps.sum()>steps[cut]
            elif key=='B':
                keep[j]=steps[1:].sum()>0
            else:
                if key=='F':
                    cut=(len(steps)-1)//2
                keep[j]=steps[:cut].sum()>0 and steps[cut+1:].sum()>0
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
