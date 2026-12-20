"""Only closed snapshots determine the first exit instruction."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from .rules245 import GROUPS,PAIRS,full,checks,power,detail as previous,FILES as PRIOR

FILES=(*PRIOR,'rules245.py')


def level(p,k,i,j,h,t):
    y=p.close[i+h,j,t]
    g,f=p.close[i,j,:2]
    prev=p.close[i-2,j,45]
    if not np.isfinite(y):
        return False
    if k=='A':
        return y>=g
    if k=='B':
        return y/p.market[i+h,t,3]>=prev/p.market[i-2,45,3]
    x,a,b,c,d=map(lambda v:Decimal(str(v)),[y,prev,p.close[i-1,j,45],g,f])
    return 2*x>=a-b+c+d


def settle(p,k,i,j,o,q,cost,cfg,limit):
    h,t=divmod(limit,54)
    return limit if limit==224 or p.present[i+h,j,t+cfg.delay:53].any() else 224


def rules(p):
    d=full(p)
    out={'D':d}
    day={}
    for k in 'ABC':
        anchor=d.anchor.copy()
        day[k]=np.zeros_like(d.signal)
        for i,j in zip(*np.where(d.signal)):
            if level(p,k,i,j,0,7):
                day[k][i,j]=True
            else:
                anchor[i,j]=next((54*h+t+1 for h in range(1,4) for t in (1,45)
                                  if level(p,k,i,j,h,t)),224)
        out[k]=replace(d,anchor=anchor)
    p.early=lambda p,k,i,j,o,q,cfg:k!='D' and day[k][i,j]
    p.quick=8
    p.execute=settle
    p.dates=out
    return out


def detail(p,b,arr,cfg):
    extra=previous(p,b,arr,cfg)
    for k,x in b.items():
        anchor=p.dates[k].anchor[x['day']+p.first,x['j']]
        extra[k].update(diff=(b['A']['sell']!=x['sell']).sum(),
                        lost=((x['q']>0)&(anchor<224)&(x['sell']>=224)).sum())
    return extra
