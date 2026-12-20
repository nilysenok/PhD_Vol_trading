"""One fixed purchase list; timing, market reference, repricing."""
from dataclasses import replace
import numpy as np
from book import Rule,shock

PAIRS=[(k,'D',0.) for k in 'ABC']
GROUPS=[tuple('ABCD')]


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    full=p.present[:,:,1:3].all(2) & np.isfinite(p.market[:,1:3,0]).all(1)[:,None]
    x,s,e=shock(ref,np.where(full,c,np.nan))
    a=Rule(ref,x,s,e,e,np.sqrt(c*ref),c,3,9)
    return dict(A=a,B=replace(a,exit='moving'),C=replace(a,exit='reprice'),
                D=replace(a,target=np.full_like(c,np.inf)))
