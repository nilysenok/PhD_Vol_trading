import numpy as np
import pandas as pd


def signals(o,h,l,c,k,end):
    v = pd.Series(c)
    low = pd.Series(l).rolling(9).min().values
    a = end&(c<v.shift().rolling(8).min().values)
    confirm = np.zeros_like(k)
    waiting = None
    for i in np.flatnonzero(end | ~k):
        if not k[i] or i==0 or not k[i-1]:
            waiting = None
            continue
        if waiting is not None and low[i]<waiting:
            confirm[i] = True
        waiting = low[i] if a[i] else None
    b = ((v.diff()<0).rolling(18).sum()>=5).values
    def down(n):
        x,y = pd.Series(h).rolling(n).max(),pd.Series(l).rolling(n).min()
        return ((x<x.shift(n))&(y<y.shift(n))).values
    early = down(9)&(np.arange(len(c))>=53)
    warnings = dict(A=confirm,A2=a,B=b&(c<v.shift(18).values),B2=b,C=early&down(27),C2=early)
    up = k&~np.r_[False,k[:-1]]
    return {key:(up,~k|(condition&~up)) for key,condition in warnings.items()}
