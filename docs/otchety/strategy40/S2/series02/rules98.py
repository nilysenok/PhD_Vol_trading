"""Passive daily benchmark versus three previous-close signals."""
import numpy as np
from book import Rule
from .daily import sources,gap as detail2
GROUPS=[]
PAIRS=[(k,'D',0.) for k in 'ABC']


def rules(p):
    z=sources(p)
    out={}
    for k,m,x,s in [('A','own','x','s'),('B','index','r','t'),('C','low','level','sd'),('D','base','x','s')]:
        e=z['base']&z[m]
        out[k]=Rule(z['ref'],z[x],z[s],e,e,np.full_like(z['ref'],np.inf),z['ref'],1,25)
    return out
