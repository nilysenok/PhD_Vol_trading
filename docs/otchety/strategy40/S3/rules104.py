import numpy as np


def plan(f,g):
    s = g['k']
    ready = np.isfinite(g['o'])
    fast = np.zeros_like(s)
    for j in range(s.shape[1]):
        t = np.flatnonzero(ready[:,j])
        stamp = np.maximum.accumulate(np.where(ready[:,j],np.arange(len(s)),0))
        fast[t[9:],j] = g['c'][t[9:],j]>g['c'][t[:-9],j]
        fast[:,j] = fast[stamp,j]
    live = s&g['right']
    now = np.arange(len(s))[:,None]+1
    a = np.maximum.accumulate((live&fast&ready)*now,axis=0)>np.maximum.accumulate((~live)*now,axis=0)
    return dict(F=fast,A=a,B=fast&s),{'C':('K1','F')}
