import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
import pandas as pd


def signals(o,h,l,c,end):
    t = np.flatnonzero(np.isfinite(c))
    d = np.flatnonzero(np.isfinite(c).reshape(-1,9).all(1))
    u = np.median(win(h.reshape(-1,9)[d].max(1),5),axis=1)
    v = np.median(win(l.reshape(-1,9)[d].min(1),5),axis=1)
    days = 9*d[9:]+8
    a = (days,(u[5:]>u[:-5])&(v[5:]>v[:-5])&(c[days]>u[5:]),c[days]<v[5:])
    w = win(l[t],5)
    pivot = w[:,2]<np.min(w[:,[0,1,3,4]],axis=1)
    old = pd.Series(np.where(pivot,w[:,2],np.nan)).ffill().shift().values
    b = (t[4:],pivot&(w[:,2]>old)&(c[t[4:]]>h[t[2:-2]]),c[t[4:]]<old)
    low,high = np.sort(win(c[t],18),axis=1)[:,[4,13]].T
    p,q = low[:-18],high[:-18]
    x,y = low[18:],high[18:]
    latest,previous = c[t[35:]],c[t[34:-1]]
    z = (t[35:],(x>p)&(y>q)&(latest>y),
         (np.minimum(latest,previous)>=p)&(np.maximum(latest,previous)<=q))
    return dict(A=a,B=b,C=z)
