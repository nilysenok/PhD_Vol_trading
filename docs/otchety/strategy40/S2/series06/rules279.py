"""Today's discount is assessed against a fixed, already observed mean."""
import numpy as np
from .rules267 import shocks
from .rules272 import (filter_first,detail,checks,power,MATCH,VARIABLE,
                       PAIRS,GROUPS,SLOTS,FILES as OLD)
FILES=(*OLD,'rules272.py')


def prior(x):
    shape=(*x.shape,50)
    out=np.full(shape,np.nan)
    out[50:]=np.lib.stride_tricks.sliding_window_view(x[:-1],50,axis=0)
    return out


def discount(v,hour,current):
    m=v.mean(-1)
    s=v.std(-1,ddof=1)
    last=v[:,:,-1]
    a=(s>0)&(last>m)&(last>v[:,:,-6])
    rise=(s>0)&(last>v[:,:,-2])&(v[:,:,-5:].max(-1)<m)
    b=rise[:,:,None]&(current>last[:,:,None])&(current<m[:,:,None])
    gap=(s>0)&(last<m-s)&(hour.max(-1)>=m-s)
    c=gap[:,:,None]&(current<(m-s)[:,:,None])
    return np.broadcast_to(a[:,:,None],current.shape),b,c


def rules(p):
    z,s,u=shocks(p)
    index=p.market[:,:,3]
    positive=index[:,SLOTS+2]>p.market[:,SLOTS,0]
    x=np.log(p.close/index[:,None,:])
    tests=discount(prior(x[:,:,45]),x[:,:,1:7],x[:,:,SLOTS+2])
    return filter_first(p,z,s,u&positive[:,None,:],tests)
