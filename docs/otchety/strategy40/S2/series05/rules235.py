"""Only earlier raw shocks may establish an old peak."""
import numpy as np
from .rules230 import starts,lag,morning,block,replace,detail as money,checks,power
from .rules234 import low,GROUPS,PAIRS,MATCH,FILES as PRIOR

FILES=(*PRIOR,'rules234.py','rules230.py')


def recovery(y,i,f):
    a,b,c,d=[np.zeros_like(f) for _ in range(4)]
    for j in range(y.shape[1]):
        hits=np.flatnonzero(f[:,j])
        for h,t in zip(hits,hits[1:]):
            if t-h>60 or h<10:
                continue
            prices=y[h-10:t+1,j]
            idx=i[h-10:t+1]
            if not np.isfinite(prices+idx).all():
                continue
            peak=max(prices[:10])
            if not prices[-1]<peak:
                continue
            d[t,j]=True
            path=prices[10:-1]
            v=min(path)
            a[t,j]=max(path)>=peak
            b[t,j]=not a[t,j] and path[-1]>v and 2*path[-1]>=v+peak
            c[t,j]=path[-1]<peak and path[-1]/idx[-2]>=max(prices[:10]/idx[:10])
    return a,b,c,d


def rules(p):
    y=p.close[:,:,45]
    cases=recovery(y,p.market[:,45,3],low(np.log(y/lag(y))))
    e=starts(p,cases[3])
    base=morning(p)
    p.standard=base.signal
    hit=p.close[:,:,1]<p.close[:,:,0]
    out={}
    for k,m in zip('ABCD',cases):
        selected=(lag(block(p,e&m,5))==1)&hit
        out[k]=replace(base,signal=selected,accept=selected)
    return out


def detail(p,b,arr,cfg):
    extra=money(p,b,arr,cfg)
    extra['C']['intersections']=[((arr[k]['q']>0)&(arr['C']['q']>0)).sum() for k in 'AB']
    return extra
