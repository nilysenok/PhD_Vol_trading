"""One-bar displacement, a failed reversal, or acceleration before the order."""
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES,rules_for,checks,power,detail
from .corridor import departure


def abrupt(p,h,v):
    return departure(p,h,v)&(v[2]>v[0])&(p.open[:,:,h-1]>=v[2])


def failed(p,h,v):
    x,y=p.close[:,:,h-3],p.close[:,:,h-2]
    return departure(p,h,v)&(v[4]<x)&(x<y)&(y<v[3])


def rapid(p,h,v):
    x,y=p.close[:,:,h-3],p.close[:,:,h-2]
    return departure(p,h,v)&(x<v[3])&(y<x)&(v[4]<y)&(y-v[4]>x-y)


def rules(p):
    return rules_for(p,dict(A=abrupt,B=failed,C=rapid,T=departure))
