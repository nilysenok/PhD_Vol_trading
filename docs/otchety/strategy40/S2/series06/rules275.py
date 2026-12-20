"""One predetermined boundary. Daily gaps never count as a crossing."""
import numpy as np
from .rules267 import shocks
from .rules272 import (filter_first,detail as history,checks,power,MATCH,VARIABLE,
                       PAIRS,GROUPS,SLOTS,FILES as OLD)
FILES=(*OLD,'rules272.py')


def infrequent(y,e):
    crossings=np.zeros_like(e,int)
    valid=np.isfinite(e)
    for lag in (1,2,3):
        data=np.roll(y[:,:,1:46],lag,axis=0)
        valid&=np.isfinite(data).all(2)
        crossings+=np.diff(data>=e[:,:,None],axis=-1).sum(2)
    valid[:3]=False
    return valid&(crossings<=2)


def rules(p):
    z,s,u=shocks(p)
    y=p.close
    e=np.roll(y[:,:,45],1,0)
    d=u&(y[:,:,SLOTS-1]>=e[:,:,None])&(y[:,:,SLOTS+2]<e[:,:,None])
    held=(np.roll(y[:,:,40:46],1,0)>=np.roll(e,1,0)[:,:,None]).all(2)
    a=np.stack([held&(y[:,:,:t]>=e[:,:,None]).all(2) for t in SLOTS],axis=2)
    b=np.stack([y[:,:,t-6:t].min(2)<e for t in SLOTS],axis=2)
    c=np.broadcast_to(infrequent(y,e)[:,:,None],d.shape)
    return filter_first(p,z,s,d,(a,b,c))


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    assert not ((b['A']['q']>0)&(b['B']['q']>0)).any()
    for k in 'AB':
        x=b[k]
        both=(x['q']>0)&(b['C']['q']>0)
        extra[k].update(overlap_c=both.sum(),amount_c=x['net'][both].sum()/100)
    return extra
