"""A contemporaneous market move measured before the fourth morning sale."""
import numpy as np
from . import horizon
from .horizon import VARIABLE,GROUPS,trade,conditional,condition_power as power,CONDITIONAL as PAIRS


from decimal import Decimal
from .horizon import FILES,condition_checks as checks


@conditional
def choose(p,k,i,j,o,q,cost,cfg):
    prior=p.close[i+3,:,45]
    now=p.close[i+4,:,1]
    if k=='C':
        valid=np.isfinite(prior+now)
        if not valid[j] or valid.sum()<13:
            return 224
        valid[j]=False
        decline=2*(now[valid]<prior[valid]).sum()>valid.sum()
        return 278 if decline and now[j]<prior[j] else 440
    x,y=p.market[i+3,45,3],p.market[i+4,1,3]
    if k=='A':
        return 440 if y<x else 224
    if y>x and np.isfinite(prior[j]+now[j]):
        d=lambda z:Decimal(str(z))
        if d(now[j])*d(x)<d(y)*d(prior[j]):
            return 440
    return 224


def rules(p):
    return horizon.run(p,choose)


def detail(p,b,arr,cfg):
    z=horizon.detail(p,b,arr,cfg)
    at_five=b['C']['due']==278
    z['C']['fifth']=horizon.pairs(p,b['C'][at_five],b['T'][at_five])
    return z
