"""Auction displacement and breadth excluding the candidate."""
import numpy as np
from book import Rule
from .daily import sources,lag,gap as detail2
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def others(a):
    return a.sum(1,keepdims=True)-a


def rules(p):
    z=sources(p)
    g,c=p.close[:,:,0],z['ref']
    seen=np.isfinite(g+c)
    count=others(seen)
    e=z['base']&z['own']&seen&(count>=10)
    tests=(g<np.sqrt(c*lag(c)),g<c,3*others(g<c)<2*count,e)
    return {k:Rule(c,z['x'],z['s'],e,e&v,np.full_like(c,np.inf),c,1,10)
            for k,v in zip('ABCD',tests)}
