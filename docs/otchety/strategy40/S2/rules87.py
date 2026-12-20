"""Location, empirical left tail and cross-section."""
import numpy as np
from k12dev import past
from book import Rule,shock
from market import others
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def third(x):
    q=np.full_like(x,np.nan)
    for j in range(x.shape[1]):
        t=np.flatnonzero(np.isfinite(x[:,j]))
        if len(t)<60:
            continue
        win=np.lib.stride_tricks.sliding_window_view(x[t,j],60)
        ix=np.searchsorted(t,np.arange(len(x)))-60
        ok=(ix>=0)&(t[ix.clip(min=0)]>=np.arange(len(x))-120)
        q[ok,j]=np.partition(win[ix[ok]],2,axis=1)[:,2]
    return q


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    x,s,e=shock(ref,np.where(p.present[:,:,1:3].all(2),c,np.nan))
    r=x-others(x,np.isfinite(x))
    t=past(r,60,120,mad=True)
    ok=(s>0)&(t>0)&(x<0)&np.isfinite(r)
    tests=dict(A=x<past(x,60,120)-2*s,B=x<third(x),C=r < -2*t,D=e)
    return {k:Rule(ref,r if k=='C' else x,t if k=='C' else s,ok&z,ok&z,np.full_like(x,np.inf),c,3,9)
            for k,z in tests.items()}
