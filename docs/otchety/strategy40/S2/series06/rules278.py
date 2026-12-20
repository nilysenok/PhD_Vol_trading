"""A same-sector decision requires no unrelated stock on its own clock."""
import numpy as np
from .rules267 import moves
from .rules276 import (filter_first,conditions,peers,detail as summary,checks,power,MATCH,VARIABLE,
                       PAIRS,GROUPS,SLOTS,market,FILES as OLD)
FILES=(*OLD,'rules276.py')


def lead(w,q,z,u,v,i):
    a=(w>=0)&(q<0)&(z>0)
    b=(w<0)&(q>=0)&(z<0)
    c=(u<0)&(v>0)&(i>0)
    return a,b,c


def rules(p):
    z,s,_,cases=conditions(p)
    w=moves(p,SLOTS-3)
    u=np.log(p.close[:,:,SLOTS+2]/p.close[:,:,SLOTS])
    q,r,v=peers(w),peers(z),peers(u)
    i=np.log(p.market[:,SLOTS+2,3]/p.market[:,SLOTS,3])[:,None,:]
    j=np.log(p.market[:,SLOTS-1,3]/p.market[:,SLOTS-3,0])[:,None,:]
    d=cases[0]&np.isfinite(w+q+r+v+i+j+market(p))
    return filter_first(p,z,s,d,lead(w,q,r,u,v,i))


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    assert not ((b['A']['q']>0)&(b['B']['q']>0)).any()
    for k in 'AB':
        x=b[k]
        both=(x['q']>0)&(b['C']['q']>0)
        extra[k].update(overlap_c=both.sum(),amount_c=x['net'][both].sum()/100)
    return extra
