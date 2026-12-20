"""Portfolio and industry losses, observed before the fourth morning sale."""
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from .panel_exit import FILES,VARIABLE,MATCH,GROUPS,PAIRS,trade,checks,detail,power,make

GROUPS81=[set(map(NAMES.index,g.split())) for g in SECTORS]


def prepare(p):
    col=np.max(np.where(p.present,np.arange(54),-1),axis=2)
    p.last=np.take_along_axis(p.close,col[:,:,None],axis=2)[:,:,0]


def decision(p,k,d,j,owners,a,cfg):
    i=p.first+d
    if k=='A':
        sector=next((group for group in GROUPS81 if j in group),set())
        same=sector&set(owners)
        return len(same)<2 or not all(p.last[i-1,h]<owners[h]['o'] for h in same)
    if k=='B':
        def loss(u):
            return np.delete(p.last[u]/p.last[u-1]-1,j).mean()<0
        return not (loss(i-1) and loss(i-2))
    if k=='C':
        move=p.last[i-1]/p.last[i-4]-1
        mean=np.delete(move,j).mean()
        return not mean<0 or not move[j]<=mean
    return True


def rules(p):
    prepare(p)
    return make(p,decision)
