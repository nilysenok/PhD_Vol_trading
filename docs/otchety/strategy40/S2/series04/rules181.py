"""Previous five-session loss, mark extension separately from the first morning."""
import numpy as np
from k12dev import past
from .longbook import block,order

GROUPS=list(zip('ABC','DTU'))
PAIRS=[(k,d,0.) for k,d in GROUPS]


def lag(a,h=1):
    out=np.full_like(a,np.nan,dtype=float)
    out[h:]=a[:-h]
    return out


def extreme(z):
    s=past(z,60,120,True)
    return z,s,(s>0)&(z<0)&(z<past(z,60,120)-2*s)


def major(x):
    obs=np.isfinite(x)
    n=obs.sum(1,keepdims=True)-obs
    up=(x>0).sum(1,keepdims=True)-(x>0)
    return (n>=12)&(2*up>n)


def week(p):
    y=p.close[:,:,45]
    i=p.market[:,45,3,None]
    x,s,e=extreme(np.log(y/lag(y,5)))
    r,h,a=extreme(x-np.log(i/lag(i,5)))
    return (x,s,e),(r,h,a&(x<0)),(x,s,e&major(x))


def rules(p):
    book={}
    for (k,d),(z,s,e) in zip(GROUPS,week(p)):
        u=block(p,e,5)
        book[k]=order(p,z,s,u,278)
        book[d]=order(p,z,s,u,55)
    return book


def detail(p,b,arr,cfg):
    extra={}
    for k,d in GROUPS:
        x,y=b[k],b[d]
        for field in ('day','j','q','debit','buy','o'):
            assert np.array_equal(x[field],y[field])
        assert np.array_equal(x['net']-x['next_net'],y['net']-y['next_net'])
        extra[k]=dict(tomorrow=(x['future_net'][:,0]-y['future_net'][:,0]).sum()/100,
                      later=x['future_net'][:,1:].sum()/100)
    return extra
