"""Week-level turnover, diagnostic removal of ex-post capacity violations."""
import numpy as np
from k12dev import past
from .longbook import GROUPS,PAIRS
from .rules181 import week,lag
from .rules182 import path,detail as summary,checks as depth,power as enough
from .rules190 import filters,FILES as PRIOR

FILES=(*PRIOR,'rules190.py')
MATCH=False


def masks(v,x):
    w=v+sum(lag(v,h) for h in range(1,5))
    q=abs(x)/np.where(w>0,w,np.nan)
    m,r=[lag(past(a,60,120),4) for a in (w,q)]
    ref=sum(lag(v,h) for h in (2,3,4))/3
    return w>m,q<r,(lag(v)<ref)&(v>ref),np.isfinite(w+q+m+r)


def rules(p):
    z,s,u=week(p)[0]
    k=slice(1,46)
    v=np.nansum(p.low[:,:,k]*p.volume[:,:,k],axis=2)
    v[p.present[:,:,k].sum(2)<40]=np.nan
    a,b,c,m=masks(v,z)
    return filters(p,z,s,u&path(p.close[:,:,45])[3]&m,(a,b,c))


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    for k,t in b.items():
        r=t[(t['q']>0)&~t['over_in'].astype(bool)&~t['over_out'].astype(bool)]
        a=[r['day']<p.split,r['day']>=p.split]
        extra.setdefault(k,{}).update(clean=[r['net'][m].sum()/100 for m in a],
                                      available=[m.sum() for m in a])
    return extra


def checks(k,s):
    return dict(**depth(k,s),capacity=min(s['base']['extra'][k]['clean'])>0)


def power(k,s):
    return enough(k,s) and min(s['extra'][k]['available'])>=20
