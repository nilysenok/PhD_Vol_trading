"""Yesterday's information is shifted once onto the trading day."""
import numpy as np
from k12dev import past


def lag(a,n=1):
    out=np.full_like(a,np.nan,dtype=float)
    out[n:]=a[:-n]
    return out


def sources(p,k=51):
    price=p.close[:,:,k]
    index=p.market[:,k,3,None]
    loglevel=np.log(price/index)
    x=np.log(price/lag(price))
    m=np.log(index/lag(index))
    r=x-m
    sx,sr=(past(v,60,120,mad=True) for v in (x,r))
    med,median=(past(v,60,120) for v in (x,r))
    center,sd=np.full_like(x,np.nan),np.full_like(x,np.nan)
    w=np.lib.stride_tricks.sliding_window_view(loglevel[:-1],50,axis=0)
    center[50:]=w.mean(axis=2)
    sd[50:]=w.std(axis=2,ddof=1)
    available=np.isfinite(x+r+loglevel)&(sx>0)&(sr>0)&(sd>0)
    return dict(ref=lag(price),x=lag(x),r=lag(r),s=lag(sx),t=lag(sr),level=lag(loglevel-center),
                sd=lag(sd),base=lag(available)==1,own=lag((x<0)&(x<med-2*sx))==1,
                index=lag((r<0)&(r<median-2*sr))==1,low=lag(loglevel<center-2.5*sd)==1)


def gap(p,books,arr,cfg):
    details={}
    for k,b in books.items():
        f=b[b['q']>0]
        before=p.close[f['day']+p.first-1,f['j'],51]
        details[k]=dict(gap=np.sum((f['o']-before)*f['q']),
                        weighted_bp=1e4*np.sum((f['o']-before)*f['q'])/max(1,np.sum(before*f['q'])))
    return details
