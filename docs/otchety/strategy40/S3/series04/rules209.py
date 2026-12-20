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
    start=s.setdefault('birth',np.full(len(old),len(held)-9))
    start[~p.prev]=9*i
    if key!='D':
        for j in np.flatnonzero(new):
            first=start[j]
            real=fills[first:,j]
            buys=np.flatnonzero(real>0)+first
            prices=d['hour_o'][:i,:,j].ravel().round(12)
            signal=d['hour_k'][:i,:,j].ravel()[first:]
            valid=np.flatnonzero(np.isfinite(prices[first:]))
            values=signal[valid]
            attempts=valid[values&~np.r_[False,values][:-1]]
            if key=='A':
                keep[j]=len(buys)==1
            elif key=='B':
                keep[j]=len(attempts)>=2 and len(buys)>0
                if keep[j]:
                    end=first+attempts[0]+np.flatnonzero(~signal[attempts[0]:])[0]
                    keep[j]=buys[0]>end
            elif key=='C':
                keep[j]=len(buys)>=2
                if keep[j]:
                    last=np.flatnonzero(real<0)[-1]+first
                    assert buys[-2]<last<buys[-1]
                    keep[j]=prices[last]>prices[buys[-2]]
            else:
                keep[j]=len(attempts)==1 if key=='E' else len(attempts)>1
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
