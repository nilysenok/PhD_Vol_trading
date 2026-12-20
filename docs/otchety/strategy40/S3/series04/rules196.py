import numpy as np
from daily3 import take
def gross(d,i,held):
    out = np.zeros(held.shape[1])
    op = d['hour_o'][:i].reshape(held.shape)
    cl = d['hour_c'][:i].reshape(held.shape)
    for j in np.flatnonzero(held[-10:].any(0)):
        today = np.flatnonzero(np.isfinite(op[-9:,j]))+len(op)-9
        if not len(today):
            continue
        before = np.flatnonzero(np.isfinite(op[:-9,j]))
        prior = np.r_[before[-1] if len(before) else 0,today[:-1]]
        entered = held[today,j].astype(bool)
        carried = held[today-1,j].astype(bool)
        a,b = today[entered],today[carried]
        out[j] = np.log(cl[a,j]/op[a,j]).sum()+np.log(op[b,j]/cl[prior[carried],j]).sum()
    return out.round(12)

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
    start = s.setdefault('start',np.zeros(len(old),int))
    start[new] = i
    close = d['hour_c'][:,8]
    if key in 'AE':
        for j in np.flatnonzero(past):
            t = start[j]-1
            members = held[t*9+8:].all(0)
            members[j] = False
            if key=='A' and not members.any():
                continue
            r = np.log(close[i-1]/close[t]).round(12)
            compare = np.round(np.median(r[members]),12) if key=='A' else 0
            if r[j]<compare:
                keep[j] = False
    if key in 'BF':
        total = s.setdefault('total',np.zeros(len(old)))
        total[new] = 0
        if past.any():
            value = gross(d,i,held)
            if key=='F' or np.round(value.sum(),12)>0:
                later = np.round(total+value,12)
                keep[past&(total>0)&(later<=0)] = False
                total[past] = later[past]
    if key=='C':
        left=old&~p.prev
        right=p.prev&~old
        if left.any() and right.any():
            v = np.log(close[i-1]/close[i-2]).round(12)
            if np.round(v[left].mean(),12)<np.round(v[right].mean(),12):
                keep[past] = False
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
