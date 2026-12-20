"""Different information clocks under the same auction order time."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES,past
from .daily import lag
from .auction import GROUPS,PAIRS,opening,movement as detail2
from rules81 import SECTORS
FILES=('auction.py','../rules81.py')


def peers(g):
    market=np.full_like(g,np.nan)
    sector=market.copy()
    for j in range(len(NAMES)):
        x=np.delete(g,j,axis=1)
        ok=np.isfinite(x).sum(1)>=10
        market[ok,j]=np.nanmedian(x[ok],axis=1)
    for group in SECTORS:
        ids=[NAMES.index(key) for key in group.split()]
        for j in ids:
            sector[:,j]=g[:,[i for i in ids if i!=j]].mean(1)
    return market,sector


def rules(p):
    d=opening(p)
    g=d.shock
    market,sector=peers(g)
    index=np.log(p.market[:,1,3,None]/lag(p.market[:,51,3,None]))
    vals=[g-market,g-sector,g-index,g]
    scales=[past(x,60,120,mad=True) for x in vals]
    ok=g<0
    for v,s in zip(vals,scales):
        ok&=np.isfinite(v)&(s>0)
    out={}
    for k,v,s in zip('ABCD',vals,scales):
        e=ok&(v < -2*s)
        out[k]=replace(d,entry=2,signal=e,accept=e,shock=v,scale=s)
    return out
