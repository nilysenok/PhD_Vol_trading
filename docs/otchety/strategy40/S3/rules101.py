import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def signals(o,h,l,c,*rest):
    t = np.flatnonzero(np.isfinite(c))
    p = c[t]
    r = np.r_[0,np.diff(np.log(p))]
    e = 1e-12
    ans = {}
    for key,source in [('A',r.clip(-.02,.02)),('A2',r)]:
        s = win(source[1:-1],50).sum(1)
        ans[key] = t[51:],(s>e)&(r[51:]>e),(s < -e)&(r[51:] < -e)
    up = p[50:]>win(h[t[:-1]],50).max(1)
    down = p[50:]<win(l[t[:-1]],50).min(1)
    low = l.reshape(-1,9).min(1)
    pair = np.flatnonzero(low[1:]>low[:-1])+1
    since = np.maximum.accumulate(np.where(abs(r)>.02+e,t//9,-1))
    pos = np.searchsorted(pair*9+8,t,side='right')
    prev = np.r_[-10,pair][pos]
    enabled = (since==-1)|(prev-1>since)
    ans['B'] = t[50:],up&enabled[50:],down
    ans['B2'] = t[50:],up,down
    q = win(r[1:],27)
    shock = abs(r[27:])>np.abs(q).sum(1)/2+e
    a = q.sum(1)
    b = q[:,-9:].sum(1)
    i = np.arange(len(a))
    last = np.maximum.accumulate(np.where(shock,i,-1))
    old = last<0
    ready = i-last>=9
    ref = p[27:][last.clip(min=0)]
    ans['C2'] = t[27:],a>e,a < -e
    ans['C'] = (t[27:],np.where(old,a>e,ready&(b>e)&(p[27:]>ref)),
                np.where(old,a < -e,~ready|(b < -e)|(p[27:]<ref)))
    return ans
