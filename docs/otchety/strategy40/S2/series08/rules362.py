"""Partial sale at the first opportunity to decline an extension."""
import numpy as np
from .split import FILES,VARIABLE,GROUPS,PAIRS,trade,checks,detail,power,make


def choice(p,k,i,j,o,q,lot,cfg):
    part=0
    if k=='B':
        history=p.vol8[i+4,j]
        cap=int(history*cfg.participation//(100*lot))*lot if np.isfinite(history) else 0
        part=max(0,q-cap)
    if k=='A' or k=='C' and np.any(p.close[i+1:i+4,j,45]>=p.raw[i,j]):
        part=(q//lot//2)*lot
    return 224,part


def rules(p):
    return make(p,choice)
