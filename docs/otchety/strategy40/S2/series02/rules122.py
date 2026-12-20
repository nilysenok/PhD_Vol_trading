"""No look-through over missing data and explicit opportunity counts."""
from dataclasses import replace
import numpy as np
from k12dev import past
from book import Rule,shock
from .auction import PAIRS,GROUPS,opening
from .rules113 import peers
from .daily import lag
FILES=('auction.py','rules113.py','../rules81.py')


def rules(p):
    u=opening(p)
    g=u.shock
    f=p.close[:,:,1]
    d=u.signal&(f<u.anchor)
    full=p.present[:,:,1:4].all(2)
    a=full&(lag(p.present[:,:,1:52].all(2))==1)
    r=p.open[:,:,1]
    y=np.where(full,p.close[:,:,3],np.nan)
    x,s,e=shock(r,y)
    missing=~np.isfinite(g)
    noindex=~np.isfinite(p.market[:,1,3,None]+lag(p.market[:,51,3,None]))
    z=g-peers(g)[0]
    t=past(z,60,120,mad=True)
    b=missing&e
    ok=np.isfinite(z+f)&(t>0)
    c=noindex&ok&(g<0)&(f<u.anchor)&(z < -2*t)
    each=lambda h:int(h[p.first:].sum())
    p.counts=dict(missing=each(missing),stock=each(missing&full&(s>0)),index_dates=each(noindex),
                  other=each(noindex&ok),B=each(b),C=each(c))
    base=replace(u,entry=4,signal=d,accept=d)
    return dict(A=replace(base,accept=d&a),B=Rule(r,x,s,b,b,u.target,y,4,10),
                C=replace(base,signal=c,accept=c,shock=z,scale=t),D=base)


def detail2(p,b,arr,cfg):
    return p.counts
