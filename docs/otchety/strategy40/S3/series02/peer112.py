"""Independent segmentation of every inactive run and its four first breaks."""
import numpy as np
import pandas as pd


def plan(g):
    k = g['k']
    prices = g['c'].reshape(-1,9,k.shape[1])
    last = pd.DataFrame(prices[:,-1]).where(np.isfinite(prices).all(1))
    seen = last.ffill().to_numpy()
    ratio = (last.shift(1)/last.shift(2))
    median = ratio.median(axis=1).where(ratio.count(axis=1)>=9)
    panel = (ratio.gt(median,axis=0) & np.broadcast_to((median<1).to_numpy()[:,None],ratio.shape)).to_numpy()
    path = {key:k.copy() for key in 'ABCH'}
    month = g['month'][::9]
    prior = np.flatnonzero(np.r_[True,month[1:]!=month[:-1]])
    border = np.full(seen.shape,np.nan)
    for i in prior[prior>=126]:
        border[month==month[i]] = last.iloc[i-126:i].min().to_numpy()
    for j in range(k.shape[1]):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        price = g['c'][t,j]
        jumps = np.diff(np.r_[0,k[t,j],0])
        begins = np.flatnonzero(jumps==1)
        for start,end,stop in zip(begins,np.flatnonzero(jumps==-1),np.r_[begins[1:],len(t)]):
            if end==len(t):
                continue
            ix = t[end:stop]
            day = ix//9
            rights = np.logical_and.accumulate(g['right'][t[end-1]:ix[-1]+1,j])[ix-t[end-1]]
            support = np.inf
            if start>=8:
                v = price[start-8:start+1]
                plus = np.diff(v)>0
                locations = np.where(plus & ~np.r_[False,plus[:-1]])[0]
                if len(locations):
                    support = v[locations[-1]]
            prev = (ix+1)//9-1
            allow = {'A':price[end:stop]>support,
                     'B':(prev>=0)&(seen[prev,j]>=border[day,j]),
                     'C':panel[day,j],
                     'H':~((ix%9==8)&(day>day[0])&last.iloc[day,j].notna().to_numpy())}
            for key,gate in allow.items():
                path[key][ix,j] = rights & np.logical_and.accumulate(gate)
        rows = np.searchsorted(t,np.arange(len(k)),side='right')
        for s in path.values():
            s[:,j] = np.r_[False,s[t,j]][rows]
    return path
