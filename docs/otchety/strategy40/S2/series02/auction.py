"""Tradable observation occurs after the call auction."""
import numpy as np
from book import Rule,shock
from .daily import lag

GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def opening(p):
    ref,g=lag(p.close[:,:,51]),p.close[:,:,0]
    x,s,e=shock(ref,g)
    return Rule(ref,x,s,e,e,np.full_like(g,np.inf),g,1,10)


def movement(p,b,arr,cfg):
    info={}
    for k,v in b.items():
        f=v[v['q']>0]
        g=p.close[f['day']+p.first,f['j'],0]
        delta=((f['o']-g)*f['q']).sum()
        info[k]=dict(delta=delta,bp=delta*1e4/max(1,(g*f['q']).sum()))
    return info
