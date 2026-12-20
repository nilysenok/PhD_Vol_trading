import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as win


def signals(o,h,l,c,end,div,index,aligned):
    e = 1e-12
    y = np.log(np.where(aligned,index,np.nan))
    x = np.where(np.isfinite(c).reshape(-1,9).all(1)&aligned,np.log(c[8::9]),np.nan)
    u,v = np.diff(x),np.diff(y)
    ratios = np.divide(u,v,out=np.full_like(u,np.nan),where=abs(v)>e)
    beta = pd.Series(ratios).rolling(20,min_periods=10).median().shift().values
    beta[~np.isfinite(pd.Series(u).rolling(20).mean().shift().values)] = np.nan
    a = win(np.log(c)-np.repeat(y,9),51)
    good = np.isfinite(a).all(1)
    tb = np.isfinite(win(u-beta*v,5)).all(1)
    tc = np.isfinite(win(x,10)).all(1)
    out = {}
    for key in ('','2'):
        w = (win(np.log(c),51) if key else a)[good]
        now = w[:,-1]
        up = now-w[:,:-1].max(1)>e
        own = np.log(c[50:])-np.log(c[:-50])>e
        out['A'+key] = np.where(good)[0]+50,up&own[good],now-w[:,:-1].min(1) < -e
        r = win(u if key else u-beta*v,5)[tb].sum(1)
        out['B'+key] = (np.where(tb)[0]+5)*9+8,(r>e)&(win(u,5)[tb].sum(1)>e),r < -e
        slope = lambda s: (win(s,10)[tc]*(np.arange(10)-4.5)).sum(1)/82.5
        a1,a2 = slope(x),slope(x if key else x-y)
        out['C'+key] = (np.where(tc)[0]+9)*9+8,(a1>e)&(a2>e),(a1 < -e)|(a2 < -e)
    return out
