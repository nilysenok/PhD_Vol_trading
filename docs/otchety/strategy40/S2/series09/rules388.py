"""First crossing or two consecutive closes in the old range."""
import numpy as np
from .milestone import GROUPS,PAIRS,VARIABLE,FILES,setup,detail,checks,power


def detect(p,k,i,j,b,o,q,cfg,r):
    if k=='F':
        return -1
    x=p.close[i,j,b:51]
    l,m,h=r['floor'],r['center'],r['roof']
    if k=='C':
        inside=(l<=x)&(x<=h)
        hit=inside[1:]&inside[:-1]
        b+=1
    else:
        hit=x>=l if k=='A' else x>h if k=='B' else x>=m
    return b+int(hit.argmax()) if hit.any() else -1


def rules(p):
    return setup(p,detect)
