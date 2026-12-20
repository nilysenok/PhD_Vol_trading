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
    start=s.setdefault('extended',np.full(len(old),-1))
    start[new]=i
    if key!='D':
        for j in np.flatnonzero(past):
            first=start[j]
            assert first>0
            xs=d['hour_c'][first:i,:,j].round(12)
            if key in 'AE':
                full=np.flatnonzero(np.isfinite(xs).all(1))
                if len(full):
                    day=xs[full[0]]
                    keep[j]=np.argmin(day)<=np.argmax(day) if key=='A' else day[-1]>=day[0]
                continue
            earlier=d['hour_c'][:first,:,j].ravel()
            origin=earlier[np.isfinite(earlier)][-1].round(12)
            seq=np.r_[origin,xs[np.isfinite(xs)]]
            if key=='B':
                b=np.flatnonzero(fills[:,j]>0)[-1]
                price=d['hour_o'][b//9,b%9,j].round(12)
                crossings=np.flatnonzero((seq[:-1]<=price)&(seq[1:]>price))+1
                keep[j]=not any((seq[z+1:]<seq[z]).any() for z in crossings)
            elif key=='C':
                low=np.minimum.accumulate(seq)
                keep[j]=not ((seq[:-1]>low[:-1])&(seq[1:]<=low[:-1])).any()
            else:
                keep[j]=seq[-1]>=origin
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
