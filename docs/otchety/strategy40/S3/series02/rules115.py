"""Current pair hurdle checked at the first valid own close of each new day."""
import numpy as np


def measures(g,f):
    good = f.fresh & np.isfinite(f.hh)
    hi = np.where(good,f.hh,np.nan)
    price = np.where(f.fresh,f.close,np.nan)
    months = g['month'][::9]
    start = np.maximum.accumulate(np.arange(len(f.ds))*np.r_[True,months[1:]!=months[:-1]])
    edge = g['k'] & ~np.vstack([np.zeros((1,17),bool),g['k'][:-1]])
    last = np.maximum.accumulate(np.where(edge.reshape(-1,9,17).any(1),
                                np.arange(len(f.ds))[:,None],-1),axis=0)
    broken = np.zeros_like(g['k'])
    for j in range(17):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        if len(t)>45:
            lows = np.lib.stride_tricks.sliding_window_view(g['l'][t[:-1],j],45).min(1)
            broken[t[45:],j] = g['c'][t[45:],j]<lows
    return hi,price,start,last,broken


def selection(key,t,held,pending,old,g,stats):
    selected = g['right'][t]
    eligible = held&~selected&~pending&g['k'][t-1]
    if key=='H':
        return eligible,[]
    lost = np.flatnonzero(eligible&g['right'][t-1])
    new = np.flatnonzero(selected&~g['right'][t-1]&~held)
    pairs = list(zip(lost,new))
    keep = np.zeros(17,bool)
    for i,_ in pairs:
        keep[i] = True
    return keep,pairs


def release(key,t,i,j,g,stats):
    hi,price,start,last,broken = stats
    d = t//9
    b = start[d]
    if key=='A':
        return d>b and (hi[d-2:d,j]>hi[d-2:d,i]).all()
    if key=='C':
        return broken[t,i] or last[d-1,j]>=b
    spread = hi[:b,j]-hi[:b,i]
    crossings = np.where((spread[:-1]<=0)&(spread[1:]>0))[0]+1
    if not len(crossings) or crossings[-1]<20:
        return False
    a = crossings[-1]
    ratio = price[a-20:d,j]/price[a-20:d,i]
    return np.isfinite(ratio).all() and ratio[:20].max()<ratio[20:].min()
