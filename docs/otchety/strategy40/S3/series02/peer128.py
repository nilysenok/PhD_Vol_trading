import pandas as pd
import numpy as np
import peer70


def plan(g):
    o,c,r = g['o'],g['c'],g['right']
    all_ok = g['k']&r
    valid = np.isfinite(o)
    d = {k:np.zeros_like(r) for k in 'AHB'}
    for j in range(o.shape[1]):
        new = np.where(r[9::9,j]&~r[8:-1:9,j])[0]*9+9
        ratio = pd.Series(o[new,j]/c[new-1,j],index=new).dropna()
        typical = ratio.rolling(3).median().reindex(new).ffill().shift().dropna().to_dict()
        change = np.diff(np.r_[0,all_ok[:,j],0])
        for start,end in zip(np.flatnonzero(change==1),np.flatnonzero(change==-1)):
            bars = np.flatnonzero(valid[start:end,j])+start
            if not bars.size:
                continue
            i = bars[0]
            prev = typical.get(i-i%9)
            higher = bars[c[bars,j]>c[i,j]]
            later = higher[0] if higher.size else end
            d['H'][i if prev is None else later:end,j] = True
            d['A'][i if prev is None or prev<=1 else later:end,j] = True
            if i%9 and c[i-1,j]<o[i,j]:
                take = bars[2*c[bars,j]<=o[i,j]+c[i-1,j]]
                i = take[0] if len(take) else end
            d['B'][i:end,j] = True
    return dict(d,J=all_ok,C=all_ok)


def execute(g,k,delays,target):
    x = peer70.execute(g['o'],target,g['right'],g['month'],*delays)
    w = x['held'].astype(float)
    if k in 'AH':
        return x,w
    for j in range(w.shape[1]):
        ix = np.flatnonzero(x['fills'][:,j]>0)
        # Identify origin by due time, allowing overnight synchronization.
        src = np.flatnonzero(x['orders'][:,j]>0)
        due = src+delays[0]+(src%9!=8)
        u = src[np.searchsorted(due,ix,side='right')-1]
        gaps = pd.Series(g['o'][ix,j]/g['c'][u,j])
        stop = (gaps>gaps.rolling(5).median().shift()).to_numpy()
        allow = np.zeros(len(w),bool)
        allow[ix] = ~stop if k=='C' else True
        for t in np.flatnonzero(w[:,j]):
            if x['fills'][t,j]==1:
                w[t,j] = .5
                continue
            w[t,j] = w[t-1,j]
            if not allow[t-1]:
                continue
            seen = t-2+int(t%9==0)
            if (g['month'][t]==g['month'][t-1] and np.isfinite(g['o'][t,j])
                    and g['k'][seen,j] and g['right'][t,j] and -1 not in x['orders'][t-2:seen+1,j]):
                w[t,j] = 1
    return x,w
