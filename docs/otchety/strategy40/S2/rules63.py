"""Yesterday's prices with common opening, closing and liquidity."""
import numpy as np
from book import Rule, shock
from rules59 import previous

PAIRS = [(key,'D',0.) for key in 'ABC']
GROUPS = [('A','B','C','D')]


def refs(p):
    vol = np.nan_to_num(p.volume[:,:,1:53])
    typical = (p.high[:,:,1:53]+p.low[:,:,1:53]+p.close[:,:,1:53])/3
    avg = np.nansum(typical*vol,axis=2)/vol.sum(2).clip(min=1)
    avg[(vol > 0).sum(axis=2) < 48] = np.nan
    yesterday = (p.close[:,:,53], np.median(p.close[:,:,47:53],axis=2), avg, p.eod)
    return dict(zip('ABCD',map(previous,yesterday)))


def rules(p):
    current = p.close[:,:,1]
    ref = refs(p)
    raw = {k: shock(r,current) for k,r in ref.items()}
    full = np.logical_and.reduce([np.isfinite(x) & (s>0) for x,s,_ in raw.values()])
    pre = previous(p.close[:,:,52])
    out = {}
    for key,(x,s,event) in raw.items():
        event &= full
        accept = event if key != 'A' else event & (ref[key]>pre) & (current<pre)
        out[key] = Rule(ref[key],x,s,event,accept,np.full_like(x,np.inf),current,2,8)
    return out
