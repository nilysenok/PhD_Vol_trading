import numpy as np
import pandas as pd


def plan(g):
    day = pd.to_datetime(g['hours'][::9]//24,unit='D')
    mon = (day-pd.to_timedelta(day.weekday,unit='D')).to_numpy(dtype='datetime64[D]').astype(int)
    signals = {}
    for names,tags in (('ABC',(mon-mon[0])//7),('HGJ',np.arange(len(day))//5)):
        prices,open_,seat = g['c'],g['o'],g['right']
        base = seat&g['k']
        a,b,z = base.copy(),base.copy(),base.copy()
        starts = np.flatnonzero(np.r_[True,tags[1:]!=tags[:-1]])*9
        stops = np.r_[starts[1:],len(base)]
        for j in range(17):
            valid = np.isfinite(prices[:,j])
            first = open_[starts,j]
            last = prices[stops-1,j]
            ok = np.array([valid[x:y].all() for x,y in zip(starts,stops)])
            ok[0] = False
            ok[:-1] &= np.diff(tags[starts//9])==1
            q = np.log(last/first)
            occupied = False
            support,hits = None,0
            for i,(u,v) in enumerate(zip(starts,stops)):
                allow = i>=2 and ok[i-2:i].all() and first[i-1]>first[i-2]
                if i>=4 and ok[i-4:i].all() and np.isfinite(first[i]):
                    x = np.cumsum(q[i-4:i])
                    y = np.log(prices[u:v,j]/first[i])+x[-1]
                    b[u:v,j] &= ~(np.round(y,12)<np.round(min(x),12))
                if support is not None:
                    hits = hits+1 if ok[i-1] and prices[u,j]>=support else 0
                    if hits==2:
                        support,hits = None,0
                for t in range(u,v):
                    if not seat[t,j]:
                        occupied,support,hits = False,None,0
                    elif valid[t]:
                        occupied = bool(base[t,j] or (occupied and allow))
                        if t and base[t-1,j] and not base[t,j]:
                            support,hits = prices[t,j],0
                    elif t:
                        b[t,j] = b[t-1,j]
                    a[t,j] = occupied
                    if support is not None:
                        z[t,j] = False
        signals.update(zip(names,(a,b,z)))
    return signals
