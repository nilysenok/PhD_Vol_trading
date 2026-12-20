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
        for j in np.flatnonzero(keep):
            t = np.flatnonzero(fills[:,j]>0)[-1]
            paid = np.round(d['hour_o'][t//9,t%9,j],12)
            bars = d['hour_c'][(t+8)//9:i,:,j].round(12)
            bars = bars[np.isfinite(bars).all(1)]
            last = np.round(d['hour_c'][i-1,8,j],12)
            keep[j] = False
            if not np.isfinite(last):
                continue
            if key in 'EF':
                keep[j] = last>paid and (key=='E' or len(bars)>0)
            elif len(bars):
                end = bars[:,8]
                if key=='A':
                    u = np.flatnonzero(end==end.max())[-1]
                    keep[j] = last>=bars[u].min()
                elif key=='B':
                    keep[j] = (end[1:]>bars[0].max()).any() and last>=bars[0].min()
                else:
                    high = np.maximum.accumulate(end)
                    points = np.flatnonzero((end[:-1]<high[:-1])&(end[1:]>=high[:-1]))
                    if len(points):
                        keep[j] = last>=end[points[-1]]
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
