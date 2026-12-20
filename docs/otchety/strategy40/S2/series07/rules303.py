"""Only closed windows can affect an order. Unobserved turnover is a veto."""
from decimal import Decimal
import numpy as np
from .rules302 import (select,detail as history,checks as required,power,GROUPS,PAIRS,
                       MATCH,VARIABLE,FILES as OLD)
FILES=(*OLD,'rules302.py')


def accept(p,i,j,h):
    t=slice(h-3,h+6)
    vol=p.volume[i,j,t]
    lo=p.low[i,j,t]
    if not (p.present[i,j,t].all() and (vol>0).all() and (lo>0).all()):
        return (False,)*3,(False,)*3
    x=[Decimal(str(v))*Decimal(str(l)) for v,l in zip(vol,lo)]
    a,b,c=[sum(x[u:u+3]) for u in (0,3,6)]
    f,g=map(lambda u:Decimal(str(p.open[i,j,u])),(h,h+3))
    v,w=map(lambda u:Decimal(str(p.close[i,j,u])),(h+2,h+5))
    faster=w<g and w*f<v*g
    return (c<b,w<Decimal(str(p.close[i,j,h-1])) and c<a,not(c>b and faster)),(True,)*3


def rules(p):
    return select(p,accept)


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    ref=b['U']
    good=(ref['q']>0)&~(ref['over_in']|ref['over_out'])
    for k in 'ABC':
        lost=good&(b[k]['q']==0)
        masks=[lost&(ref['day']<p.split),lost&(ref['day']>=p.split)]
        extra[k].update(absent=[m.sum() for m in masks],removed=[-ref['net'][m].sum()/100 for m in masks])
    return extra


def checks(k,s):
    return dict(**required(k,s),pressure=min(s['base']['extra'][k]['removed'])>0)
