import numpy as np
import pandas as pd


def signals(o,h,l,c,*rest):
    t = np.where(np.isfinite(o))[0]
    x = pd.Series(c[t])
    r = np.log(x/x.shift())
    data = {}
    for k,y in [('A2',r),('A',r.clip(-.02,.02))]:
        s = y.shift().rolling(50).sum()
        data[k] = t[51:],((s>1e-12)&(r>1e-12)).values[51:],((s < -1e-12)&(r < -1e-12)).values[51:]
    high = pd.Series(h[t]).rolling(50).max().shift()
    low = pd.Series(l[t]).rolling(50).min().shift()
    trigger = (x>high).values
    stop = (x<low).values
    data['B2'] = t[50:],trigger[50:].copy(),stop[50:]
    wait = None
    for j in np.flatnonzero((r.abs()>.02+1e-12)|(t%9==8)):
        day = t[j]//9
        if abs(r.iat[j])>.02+1e-12:
            wait = j if wait is None else wait
            shock_day = day
        elif wait is not None and day>=shock_day+2 and t[j]%9==8:
            section = l[t[j]-17:t[j]+1]
            if np.isfinite(section).all() and min(section[:9])<min(section[9:]):
                trigger[wait:j] = False
                wait = None
    if wait is not None:
        trigger[wait:] = False
    data['B'] = t[50:],trigger[50:],stop[50:]
    s = r.rolling(27).sum().to_numpy()
    a,b = s>1e-12,s < -1e-12
    data['C2'] = t[27:],a[27:].copy(),b[27:].copy()
    jumps = np.flatnonzero(r.abs()-r.abs().rolling(27).sum()/2>1e-12)
    fast = r.rolling(9).sum().values
    for start,end in zip(jumps,np.r_[jumps[1:],len(r)]):
        p = slice(start,min(start+9,end))
        a[p],b[p] = False,True
        q = slice(start+9,end)
        a[q] = (fast[q]>1e-12)&(x.values[q]>x.iat[start])
        b[q] = (fast[q] < -1e-12)|(x.values[q]<x.iat[start])
    data['C'] = t[27:],a[27:],b[27:]
    return data
