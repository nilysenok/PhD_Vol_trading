"""Prices below the prior lows and displacement recovered before entry."""
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES,rules_for,checks,power,detail
from .corridor import departure


def spike(p,h,v):
    return departure(p,h,v)&(v[4]<p.low[:,:,h-9:h-3].min(2))


def body(p,h,v):
    return departure(p,h,v)&(p.open[:,:,h-1]<v[0])


def retrace(p,h,v):
    m=p.low[:,:,h-3:h-1].min(2)
    return (departure(p,h,v)&(m<p.low[:,:,h-9:h-3].min(2))&(m<p.low[:,:,h-1])
            &(v[4]>m)&(v[4]-m>=v[2]-v[0]))


def rules(p):
    return rules_for(p,dict(A=spike,B=body,C=retrace,T=departure))
