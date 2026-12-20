"""Causal five-date delay, sector rotation and fixed-seed priority."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES
from .daily import sources,lag
from .rules126 import flags
from rules81 import SECTORS
FILES=('auction.py','rules126.py','../rules81.py')
GROUPS=list(zip('ABC','XTU'))
PAIRS=[(k,v,0.) for k,v in GROUPS]


def one(e,score):
    out=np.zeros_like(e)
    days=np.flatnonzero(e.any(1))
    out[days,np.where(e,score,np.inf).argmin(1)[days]]=True
    return out


def rules(p):
    y,z,u=flags(p)
    ok=sources(p)['base']&(u.scale>0)&np.isfinite(u.shock+p.close[:,:,1])
    start=y&(lag(y)==0)
    a=start&ok
    x=(lag(start,5)==1)&ok
    b=np.zeros_like(y)
    t=b.copy()
    for sector in SECTORS:
        ids=[NAMES.index(key) for key in sector.split()]
        b[:,ids]=z[:,ids]&ok[:,ids].all(1,keepdims=True)
        t[:,ids]=np.roll(b[:,ids],1,axis=1)
    events=(y|z)&ok
    c=one(events,~z)
    random=np.random.Generator(np.random.PCG64(13501)).random(y.shape)
    out={}
    for k,v in zip('AXBTCU',[a,x,b,t,c,one(events,random)]):
        out[k]=replace(u,entry=2,signal=v,accept=v,budget='fixed')
    return out


def detail2(p,b,arr,cfg):
    info={}
    for k,v in b.items():
        spend=np.array([part.sum() for part in np.split(arr[k]['debit'],[p.split])],float)/100
        net=np.array([part.sum() for part in np.split(arr[k]['net'],[p.split])],float)/100
        info[k]=dict(spend=spend,rate=1e4*net/spend.clip(min=1))
    return info
