"""Breadth observed before placing the order. No date exclusions."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES
from .daily import sources
from .rules126 import flags
from .auction import PAIRS,GROUPS
from rules81 import SECTORS
FILES=('auction.py','rules126.py','../rules81.py')


def breadth(g):
    n=np.isfinite(g).sum(1,keepdims=True)
    b=(g<0).sum(1,keepdims=True)
    return n>=11,(n<=3*b)&(3*b<=2*n),3*b<2*n


def rules(p):
    y,g,u=flags(p)
    z=sources(p)
    valid,normal,calm=breadth(u.shock)
    e=(y|g)&valid
    masks=[g&normal,y&calm&(p.close[:,:,1]>u.reference),g&(abs(z['x'])<=z['s']),e]
    return {k:replace(u,entry=2,signal=e,accept=e&m) for k,m in zip('ABCD',masks)}


def detail2(p,b,arr,cfg):
    info={}
    for k in 'ABC':
        total=arr[k]['net'].sum(0)
        info[k]=[np.delete(total,[NAMES.index(t) for t in s.split()]).sum()/100 for s in SECTORS]
    return info
