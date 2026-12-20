"""One index-relative event, three independent exits."""
from dataclasses import replace
import numpy as np
from k12dev import past
from book import Rule
PAIRS=[(k,'D',0.) for k in 'ABC']
GROUPS=[tuple('ABCD')]


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,3]
    full=p.present[:,:,1:4].all(2)&np.isfinite(p.market[:,1:4,0]).all(1)[:,None]
    x=np.log(c/ref)-np.log(p.market[:,3,3]/p.market[:,1,0])[:,None]
    x=np.where(full,x,np.nan)
    s=past(x,60,120,mad=True)
    e=(s>0)&(x < -2*s)
    d=Rule(ref,x,s,e,e,np.full_like(c,np.inf),c,4,19)
    return dict(A=replace(d,target=c*np.exp(-x),exit='moving'),B=replace(d,exit='wave'),
                C=replace(d,exit='stale'),D=d)
