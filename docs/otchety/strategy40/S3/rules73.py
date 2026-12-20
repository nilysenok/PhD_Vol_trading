"""Trend components on a shared hourly clock."""
import numpy as np
import pandas as pd


def signals(o,h,l,c,end):
    ix = np.flatnonzero(np.isfinite(c))
    p = pd.Series(c[ix])
    x = np.log(p)
    eps = 1e-12
    def output(b,s):
        return ix[135:],b.to_numpy()[135:],s.to_numpy()[135:]
    a,b = (x.rolling(k).mean() for k in (45,135))
    hi = p>pd.Series(h[ix]).shift().rolling(50).max()
    lo = p<pd.Series(l[ix]).shift().rolling(50).min()
    weekly = pd.concat([p.diff(45).shift(k) for k in (0,45,90)],axis=1).median(axis=1)
    f,m,s = (x.ewm(span=k,adjust=False).mean() for k in (9,45,135))
    early = (s.diff().shift()>eps)&(f-m < -eps)&((f-m).diff()>eps)&(x.diff(45)>eps)
    return dict(A=output(a-b>eps,(a.diff() < -eps)&(b.diff() < -eps)),
                A2=output(a.diff()>eps,a.diff() < -eps),B=output(hi&(weekly>0),lo),
                B2=output(hi,lo),C=output(early,(m.diff() < -eps)&(f-m < -eps)),
                C2=output(m.diff()>eps,m.diff() < -eps))
