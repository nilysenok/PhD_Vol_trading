"""One-day carry or two intraday orders for a prior daily event."""
from dataclasses import replace
import numpy as np
from book import Rule
from .daily import sources,lag
from rules76 import detail
FILES=('../rules76.py','../rules65.py')
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def starts(e,first):
    out=np.zeros_like(e)
    for i in range(first,len(e)-1):
        out[i]=e[i]&~out[i-1]
    return out


def rules(p):
    z=sources(p)
    e=starts(z['base']&z['low'],p.first)
    h=np.log(p.close[:,:,41]/p.market[:,41,3,None])
    limit=np.log(z['ref']/lag(p.market[:,51,3,None]))-z['level']-2.5*z['sd']
    p.hold=e
    p.calm=e&(h<limit)
    d=Rule(z['ref'],z['level'],z['sd'],e,e,np.full_like(h,np.inf),e.astype(float),1,43)
    more=e|(lag(e)==1)
    return dict(A=replace(d,exit='hold'),B=replace(d,exit='calm'),
                C=replace(d,signal=more,accept=more,exit='reopen'),D=d)


def detail2(p,b,arr,cfg):
    info=detail(p,b)
    for k in 'AB':
        v=info[k]
        legs=b[k][b[k]['sell']>=54]
        sec=legs['next_net'].sum()/100
        v['second']=sec
        v['first_edge']=(b[k]['net'].sum()-b['D']['net'].sum())/100-sec
        v['post_gap']=sec-v['overnight']
    return info
