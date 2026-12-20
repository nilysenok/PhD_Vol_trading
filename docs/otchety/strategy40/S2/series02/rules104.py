"""One fixed relative state, three causal trend measurements."""
import numpy as np
from book import Rule
from .daily import sources,lag
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def mean200(x):
    out=np.full_like(x,np.nan)
    for j in range(x.shape[1]):
        ids=np.flatnonzero(np.isfinite(x[:,j]))
        if len(ids)<200:
            continue
        left=np.searchsorted(ids,np.arange(len(x)))-200
        ok=(left>=0)&(ids[left.clip(min=0)]>=np.arange(len(x))-220)
        win=np.lib.stride_tricks.sliding_window_view(x[ids,j],200)
        out[ok,j]=win[left[ok]].mean(1)
    return out


def rules(p):
    z=sources(p)
    x,m=p.close[:,:,51],p.market[:,51,3,None]
    a,b=mean200(x),mean200(m)
    valid=np.isfinite(a+b)
    for k in (1,5,21):
        valid &= np.isfinite(lag(x,k)+lag(m,k))
    e=z['base']&z['low']&(lag(valid)==1)
    tests=(x>a,(m>b)&(m>lag(m,5)),lag(x)>lag(x,21),valid)
    return {k:Rule(z['ref'],z['level'],z['sd'],e,e&(lag(v)==1),np.full_like(x,np.inf),z['ref'],1,10)
            for k,v in zip('ABCD',tests)}


def detail2(p,b,arr,cfg):
    info={}
    for k,v in b.items():
        f=v[v['q']>0]
        d=f['day']+p.first
        y=p.market[d,f['sell'],0]/p.market[d,f['buy'],0]-1
        market=np.nan_to_num(y)*f['o']*f['q']
        net=f['net']/100-market
        first=f['day']<p.split
        info[k]=dict(missing=(~np.isfinite(y)).sum(),market=market.sum(),
                     adjusted=[net[z].sum() for z in (first,~first)])
    return info
