"""Common gap versus daily, auction and realized range units."""
from dataclasses import replace
import numpy as np
from k12dev import past
from .daily import lag
from .auction import GROUPS,PAIRS,opening,movement as detail2
FILES=('auction.py',)


def yesterday(p):
    t=(slice(None),slice(None),slice(1,52))
    hi=np.where(p.present[t],p.high[t],-np.inf).max(2)
    lo=np.where(p.present[t],p.low[t],np.inf).min(2)
    return lag(np.log(np.where((p.present[t].sum(2)>=45)&(hi>lo),hi/lo,np.nan)))


def rules(p):
    d=opening(p)
    g=d.shock
    x=np.log(d.reference/lag(d.reference))
    s=past(x,60,120,mad=True)
    r=yesterday(p)
    valid=np.isfinite(g+r)&(s>0)&(d.scale>0)&(g<0)
    test=[g<past(x,60,120)-2*s,g<past(g,60,120)-2*d.scale,g < -r,g<-.01]
    return {k:replace(d,signal=valid&w,accept=valid&w,entry=2) for k,w in zip('ABCD',test)}
