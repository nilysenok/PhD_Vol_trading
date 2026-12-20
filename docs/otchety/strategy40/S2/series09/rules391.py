"""Recognize a market-wide displacement only after synchronous closes."""
import numpy as np
from .milestone import GROUPS,PAIRS,VARIABLE,FILES as COMMON,setup,checks,power
from .rules390 import detail

FILES=(*COMMON,'rules390.py')


def detect(p,k,i,j,b,o,q,cfg,r):
    if k=='F':
        return -1
    t=b-cfg.delay
    x=p.close[i,j,b:51]
    floor,mid=r['floor'],r['center']
    if k=='T':
        hit=x>=mid
    elif k=='B':
        other=p.close[i,:,b:51]
        ref=p.close[i,:,t-9:t-3].min(1)[:,None]
        valid=np.isfinite(other)&np.isfinite(ref)
        valid[j]=False
        n=valid.sum(0)
        hit=(x<floor)&(n>=12)&(((other<ref)&valid).sum(0)*2>n)
    else:
        market=p.market[i,b:51,3]
        band=p.market[i,t-9:t-3,3]
        mask=market<band.min()
        hit=mask&(x<floor) if k=='A' else mask&(x<mid)&(x*np.median(band)>=mid*market)
    return b+int(hit.argmax()) if hit.any() else -1


def evening(p,k,i,j,b,t,cfg):
    return t+1 if t>=0 else 51


def rules(p):
    return setup(p,detect,fallback=evening)
