"""Intraday observed ranges at identical cut-offs."""
import numpy as np
from series02.daily import lag
from .night import events,starts,books,filtered,normal as checks
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def crossing(l,h,e):
    pl,ph=lag(l),lag(h)
    ql=np.maximum.reduce([lag(l,i) for i in range(1,6)])
    qh=np.minimum.reduce([lag(h,i) for i in range(1,6)])
    return np.isfinite(ql+qh+l+h),[h>=pl,(l<pl)&(e>=pl)&(e<=ph),(ql<=qh)&(l<=qh)&(h>=ql)]


def rules(p):
    z,s,e=events(p)[0]
    ok,m=crossing(p.low[:,:,1:46].min(2),p.high[:,:,1:46].max(2),p.close[:,:,45])
    return books(p,z,s,starts(p,e)&ok,m)


def detail2(p,b,arr,cfg):
    extra=filtered(p,b,arr,cfg)
    v=b['D'][(b['D']['q']>0)&(b['A']['q']==0)]
    extra['A'].update(avoided=len(v),negative=(v['net']<0).sum(),cost=v['net'].sum()/100)
    return extra
