"""One common three-session markdown, followed by four identical overnight exposures."""
import numpy as np
from dataclasses import replace
from k12dev import past
from series04.rules182 import bands,detail,checks,power
from .rules230 import GROUPS,PAIRS,MATCH,lag,strongest,block,starts,morning,FILES as PRIOR

FILES=(*PRIOR,'rules230.py','../series04/rules182.py')


def path(w,r,u,v,y):
    a=(v<u)&(y/v<v/u)
    ratios=np.minimum(np.minimum(u/r,v/u),y/v)
    b=(r>w)&(r>u)&(u>v)&(v>y)&(y<w)&(ratios**2>=y/r)
    c=(u<v)&(v<r)&(y<u)
    return a,b,c


def rules(p):
    y=p.close[:,:,45]
    w,r,u,v=[lag(y,t) for t in (4,3,2,1)]
    z=np.log(y/r)
    med,s=past(z,60,120),past(z,60,120,True)
    p.deep=lag(z<med-2*s)==1
    raw=np.isfinite(w+u)&(z<0)&(y<v)&(s>0)&(z<med-s)
    selected=starts(p,raw)&(lag(strongest(y),2)==1)
    e=(lag(block(p,selected,5))==1)&(p.close[:,:,1]<p.close[:,:,0])
    d=replace(morning(p),signal=e,accept=e)
    return dict(D=d,**{k:replace(d,accept=e&(lag(m)==1)) for k,m in zip('ABC',path(w,r,u,v,y))})
