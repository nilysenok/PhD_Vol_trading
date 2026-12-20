"""Three nonoverlapping late windows, each with a regular entry."""
from .late import (regular,build,fall,strongest,details,accept as checks,enough as power,
                   WINDOWS,PAIRS,GROUPS,FILES,MATCH,VARIABLE)


def rules(p):
    strong=strongest(p.close[:,:,45])
    dates=regular(p)
    requests={h:{k:strong&fall(p,t,h),r:dates} for (t,h),(k,r,_) in zip(WINDOWS,PAIRS)}
    return build(p,requests)


def detail(p,b,arr,cfg):
    return details(p,b,cfg)
