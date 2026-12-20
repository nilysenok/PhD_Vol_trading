"""Measure the cash actually received after crossing a net break-even price."""
from decimal import Decimal
import numpy as np
from book import charge,price
from .milestone import GROUPS,PAIRS,VARIABLE,FILES,setup,detail as summary,checks,power


def pays(x,q,cost,bp):
    value,fee=charge(q,price(x,-bp))
    return value-fee>=cost


def detect(p,k,i,j,b,o,q,cfg,r):
    if k=='F':
        return -1
    x=p.close[i,j,b:51]
    if k in 'AT':
        level=Decimal(str(r['center']))
        if k=='A':
            level=(level+Decimal(str(o)))/2
        return next((t for t,v in enumerate(x,b) if np.isfinite(v) and Decimal(str(v))>=level),-1)
    cost=sum(charge(int(q),price(o,cfg.bp)))
    last=None
    for t,v in enumerate(x,b):
        if not np.isfinite(v):
            continue
        if last is None:
            if not pays(v,int(q),cost,cfg.bp):
                continue
            if k=='B':
                return t
        elif v<=last:
            return t
        last=v
        if t==50:
            return t
    return -1


def rules(p):
    return setup(p,detect)


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    for k in 'ABCT':
        x=b[k]
        seen=b['B']['trigger']>=0 if k=='C' else x['trigger']>=0
        red=seen&(x['net']<0)
        extra[k]['realized']=[(seen[m].sum(),x['net'][m&seen].sum()/100,
                               red[m].sum(),x['net'][m&red].sum()/100)
                              for m in (x['day']<p.split,x['day']>=p.split)]
    return extra
