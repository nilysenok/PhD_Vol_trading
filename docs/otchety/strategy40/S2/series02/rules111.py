"""Final closing print, continuous reference or average as gap anchor."""
import numpy as np
from book import Rule,shock
from performance import contrast
from .daily import lag
from .auction import GROUPS,PAIRS,movement
FILES=('auction.py',)


def rules(p):
    g=p.close[:,:,0]
    h=lag(p.close[:,:,45])
    close=p.close[:,:,1:52]
    n=np.isfinite(close).sum(2)
    q=np.where(n>=45,np.nansum(close,axis=2)/n.clip(min=1),np.nan)
    anchors=dict(A=lag(p.close[:,:,51]),B=lag(q),D=lag(p.close[:,:,53]))
    vals={k:shock(r,g) for k,r in anchors.items()}
    ok=np.isfinite(h)
    for x,s,e in vals.values():
        ok&=np.isfinite(x)&(s>0)
    out={}
    for k in 'ABCD':
        key='A' if k=='C' else k
        x,s,e=vals[key]
        active=e&ok
        if k=='C':
            active&=anchors['A']>=h
        out[k]=Rule(anchors[key],x,s,active,active,np.full_like(x,np.inf),g,1,10)
    return out


def detail2(p,b,arr,cfg):
    return dict(movement(p,b,arr,cfg),extra=contrast(p,arr['C'],arr['A'],cfg,0,False))
