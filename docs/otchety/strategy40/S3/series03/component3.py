"""Five observed sessions only. All three cross-sectional orders use the same domain."""
import numpy as np
from night3 import bars,walk


def parts(p,d):
    a,b = bars(d,p.day,p.day-5)
    valid = p.valid&np.isfinite(a+b).all(0)
    ranks = np.flatnonzero(valid)
    x,y = np.sum(a,axis=0),np.sum(b,axis=0)
    values = np.where(valid,np.array([x,y,x+y]),np.nan).round(12)
    heads = tuple(ranks[np.argmax(v[ranks])] if len(ranks) else None for v in values)
    return values,heads


def records(p,d):
    result = {}
    for j in sorted(p.first):
        hist = walk(d,p.day,p.day-5,j)
        if hist:
            a,b = map(sum,hist)
            result[j] = tuple(round(v,12) for v in (a,b,a+b))
    return result,tuple(max(result,key=lambda j:result[j][k],default=None) for k in range(3))
