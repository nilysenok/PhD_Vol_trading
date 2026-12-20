"""Separate prior stability, ongoing pressure and the premium to the old range."""
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES,rules_for,checks,power,detail


def wide(p,h,v):
    return v[-1]&(100*v[4]<99*v[3])


def quiet(p,h,v):
    l,m,r,o,c,_=v
    return wide(p,h,v)&(200*(r-l)<=m)&(o>=l)&(o<=r)&(c<l)


def lower(p,h,v):
    l,m,r,o,c,_=v
    return wide(p,h,v)&(p.close[:,:,h-4]<p.close[:,:,h-9:h-4].min(2))&(o<=m)&(c<l)


def upper(p,h,v):
    l,m,r,o,c,_=v
    return wide(p,h,v)&(o*2>=l+r)&(o<=r)&(100*c<99*l)


def rules(p):
    return rules_for(p,dict(A=quiet,B=lower,C=upper,T=wide))
