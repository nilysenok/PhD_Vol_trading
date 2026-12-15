"""K754. Terminal size under a fixed probability contrast."""
import numpy as np
from . import queue750 as z


def even(x,u):
    n,r=divmod(x,u)
    return n+int(2*r>u or (2*r==u and n%2==1))


def distribution(y,u):
    rank=z.Rank(y,u)
    prefix=[0]
    for j in rank.order:
        prefix.append(prefix[-1]+even(y[j]*10**32,u[j]))
    return rank,prefix


def moments(dist,D,u):
    rank,prefix=dist
    n=rank.split(D,u)
    return prefix[n]*(len(rank.val)-n),(prefix[-1]-prefix[n])*n


def price(lo,hi,p):
    if lo==0 or not 0<p<1:
        return 0.
    if hi<lo:
        raise ValueError('inverted')
    a,b=float(p).as_integer_ratio()
    return ((hi-lo)*b)/(b*lo+a*(hi-lo))


def slopes(past,base,raw,tape,cut,valid,p):
    K=np.zeros((*p.shape,4))
    med=z.market(raw)[:,2]
    for i in range(17):
        y,d,m=z.personal(past,base,i,tape,cut)
        dist=[distribution(y,u) for u in ([1]*len(y),d,m)]
        for j in np.flatnonzero(valid[:,i]):
            D=int(raw[j,i,int(base=='R')])
            v=[moments(r,D,u) for r,u in zip(dist,(1,D,med[j]))]
            if any(lo==0 for lo,hi in v) or not 0<p[j,i]<1:
                continue
            k=[price(lo,hi,p[j,i]) for lo,hi in v]
            assert min(k)>0 and max(k)<=1/p[j,i]+1.e-12
            K[j,i]=[1.]+k
    active=K[...,0]>0
    stats=dict(requests=p.size,unsupported=(~valid).sum(),share=(~valid).mean(),
               refused=(valid&~active).sum(),active=active.sum())
    for i,c in enumerate('ADM',1):
        stats[c]=K[...,i][active].mean() if active.any() else 0.
    return K,stats


def forecast(xp,b):
    value=xp*(1+b)
    if not (np.isfinite(value)&(value>0)).all():
        raise ValueError('invalid')
    return value


def effects(y,v,xp,adjust):
    ok=y>0
    w=1./(ok.shape[1]*ok.sum(0))[np.nonzero(ok)[1]]
    r=y[ok]/xp[ok]
    dates,index=np.unique(v[ok],return_inverse=True)
    for rule,u in adjust.items():
        b=u[ok]
        a=-b/(1+b)
        lev=(r-1)*b
        fee=r*b*b/(1+b)+(np.log1p(b)-b)
        lin=a*(1-r)
        cost=a-np.log1p(a)
        np.testing.assert_allclose(lev-fee,lin-cost,rtol=1.e-12,atol=1.e-13)
        gain=w*(lin-cost)
        parts=np.bincount(index,weights=gain)
        delta=gain.sum()
        flips=int((np.sign(delta)*(delta-parts)<-1.e-12).sum()) if abs(delta)>1.e-12 else 0
        yield dict(rule=rule,changed=(u!=0).sum(),used=(b!=0).sum(),linear=(w*lin).sum(),
                   cost=(w*cost).sum(),gain=delta,level=(w*lev).sum(),fee=(w*fee).sum(),
                   dates=len(dates),win=(parts>1.e-12).sum(),flips=flips)
