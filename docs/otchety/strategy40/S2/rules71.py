"""Common wait; only the market after the event determines cancellation."""
from dataclasses import replace
import numpy as np
from book import Rule,shock
from market import past
from rules59 import previous
from rules70 import attribution

PAIRS=[(k,'D',0.) for k in 'ABC']
GROUPS=[tuple('ABCD')]


def rules(p):
    ref,c,last=previous(p.close[:,:,53]),p.close[:,:,1],p.close[:,:,3]
    x,s,e=shock(ref,c)
    valid=np.isfinite(p.market[:,1:4,0]).all(1)[:,None]
    m=np.log(p.market[:,1,3]/p.market[:,1,0])[:,None]
    v=np.where(valid,np.log(p.market[:,3,3]/p.market[:,1,3])[:,None],np.nan)
    t=past(v,60,120,mad=True)
    e &= p.present[:,:,1:4].all(2)&valid&(t>0)&(last<np.sqrt(c*ref))
    a=v>=0
    b=(m<0)&(v>0)&(v>=-m/2)
    quiet=(abs(v)<=t/2)&(np.log(last/ref)-v<x/2)
    d=Rule(ref,x,s,e,e,np.full_like(x,np.inf),c,4,10)
    return {k:replace(d,accept=e&z) for k,z in zip('ABCD',(a,b,quiet,e))}
