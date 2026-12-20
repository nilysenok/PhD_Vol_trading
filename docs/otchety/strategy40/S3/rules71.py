"""Direct pairwise slopes, order statistics and session votes."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows


def signals(o, h, l, c, end):
    ix = np.flatnonzero(np.isfinite(c))
    p = c[ix]
    x = np.log(p)
    a = windows(x, 28)
    i, j = np.triu_indices(27, k=1)
    b = np.concatenate([np.median((w[:,j]-w[:,i])/(j-i), axis=1)
                        for w in np.array_split(a, 1 + len(a)//1000)])
    r = a - b[:,None] * np.arange(28)
    top = r[:,-1] - r[:,:-1].max(1)
    bottom = r[:,-1] - r[:,:-1].min(1)
    old = windows(p, 36)
    mid = np.median(old[:,:18], axis=1)
    recent = np.sort(old[:,18:], axis=1)
    days = np.flatnonzero(np.isfinite(c).reshape(-1,9).all(1))*9+8
    intraday = np.sign(c[days] - o[days-8])
    daily = np.sign(np.diff(c[days]))
    a1, a2 = [np.median(windows(s,5), axis=1) for s in (intraday[1:], daily)]
    return dict(A=(ix[27:], (b>1e-12)&(top>1e-12), (b < -1e-12)&(bottom < -1e-12)),
                B=(ix[35:], recent[:,4]>mid, recent[:,-5]<mid),
                C=(days[5:], (a1>0)&(a2>0), (a1<0)&(a2<0)))
