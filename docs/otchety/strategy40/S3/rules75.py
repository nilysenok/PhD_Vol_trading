import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as windows


def signals(o,h,l,c,end):
    valid = np.isfinite(c)
    days = c.reshape(-1,9)
    complete = valid.reshape(-1,9).all(1)
    out = {}
    t = np.flatnonzero(valid)
    up = np.r_[np.zeros(50,bool),c[t[50:]]>windows(h[t],50)[:-1].max(1)]
    hourly = pd.DataFrame(np.log(c/o).reshape(-1,9))
    scale = hourly.abs().rolling(20).mean().shift()
    z = (hourly/scale.where(scale>0)).values.flatten()
    for alt,k in (('',8),('2',7)):
        d = np.flatnonzero(complete if not alt else np.isfinite(days[:,[4,8]]).all(1))
        w = windows(days[d,4],6)
        out['A'+alt] = d[5:]*9+8,w[:,-1]>w[:,:-1].max(1),w[:,-1]<w[:,:-1].min(1)
        ix = np.flatnonzero(np.isfinite(z)&((~end) if alt else True))
        x = windows(z[ix],45).sum(1)
        out['B'+alt] = ix[44:],(x>0)&(c[ix[44:]]>c[ix[:-44]]),x<0
        floor = pd.Series(days[:,k]).where(complete).dropna().rolling(5).min()
        levels = floor.reindex(np.arange(len(days))).ffill().shift().values
        out['C'+alt] = t,up,(t%9==k)&(c[t]<levels[t//9])
    return out
