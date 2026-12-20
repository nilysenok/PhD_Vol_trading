"""Occupation by sector, deepest discount or oldest order."""
from rules81 import SECTORS
from k12dev import NAMES
import numpy as np
from .crowd import FILES,VARIABLE,GROUPS,PAIRS,trade,checks,detail,power,make

GROUPS81=[set(map(NAMES.index,g.split())) for g in SECTORS]


def choice(p,k,i,ready,owners,cfg):
    if k in 'TX' or not ready:
        return set()
    if k=='U':
        return set(ready)
    if k=='A':
        return set(ready).difference(*(g for g in GROUPS81 if 2*len(owners&g)>len(g)))
    if k=='C':
        return {min(ready,key=lambda j:(ready[j]['buy'],j))}
    z={j:p.close[i,j,1]/p.raw[i-4,j] for j in ready if np.isfinite(p.close[i,j,1])}
    return {min(z,key=lambda j:(z[j],j))} if z else set()


def rules(p):
    return make(p,choice)
