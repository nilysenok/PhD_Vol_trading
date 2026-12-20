"""One limit, time versus information-based expiry."""
from dataclasses import replace
import numpy as np
from book import Rule,shock
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    full=p.present[:,:,1:3].all(2)&np.isfinite(p.market[:,1:3,0]).all(1)[:,None]
    x,s,e=shock(ref,np.where(full,c,np.nan))
    d=Rule(ref,x,s,e,e,np.full_like(x,np.inf),c*.999,3,9,exit='rest')
    return dict(A=replace(d,exit='phase'),B=replace(d,exit='depleted'),C=replace(d,exit='follows'),D=d)
