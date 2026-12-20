"""Yesterday underperformance partitioned by its source."""
import numpy as np
from book import Rule
from .daily import sources,lag
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def split(x,m,s):
    return dict(A=(x < -.5*s)&(m>=0),B=(x < -.5*s)&(m<0),
                C=(abs(x)<=.5*s)&(m>0),D=np.ones_like(x,bool))


def rules(p):
    z=sources(p)
    e=z['base']&z['index']
    idx=p.market[:,51,3,None]
    m=lag(np.log(idx/lag(idx)))
    return {k:Rule(z['ref'],z['r'],z['t'],e,e&a,np.full_like(z['ref'],np.inf),z['ref'],1,10)
            for k,a in split(z['x'],m,z['s']).items()}


def detail2(p,b,arr,cfg):
    info={}
    for k,v in b.items():
        f=v[v['q']>0]
        d=f['day']+p.first
        y=p.market[d,f['sell'],0]/p.market[d,f['buy'],0]-1
        good=np.isfinite(y)
        market=(y[good]*f['o'][good]*f['q'][good]).sum()
        info[k]=dict(missing=(~good).sum(),market=market,relative=f['gross'][good].sum()/100-market)
    return info
