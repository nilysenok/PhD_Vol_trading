"""Observed close is a decision input, never a guaranteed sale price."""
import numpy as np
from book import charge,price
from .longbook import GROUPS,PAIRS
from .rules194 import base,checks,detail as summary,FILES as PRIOR

FILES=(*PRIOR,'rules194.py')


def response(p,k,t,j,opening,q,pay,cfg,limit):
    if k=='D' or limit!=278:
        return limit
    y=p.close[:,:,45]
    d=t-p.first
    debit=charge(q,price(opening,cfg.bp))[0]
    seen=False
    for h in range(1,5):
        e=y[t+h,j]
        if not np.isfinite(e):
            continue
        total,fee=charge(q,price(e,-cfg.bp))
        estimate=total-fee-pay-debit*sum(p.rf[d+1:d+h+1])
        a=k=='A' and estimate>=0
        b=k=='B' and opening<y[t-1,j] and 2*e>=opening+y[t-1,j]
        c=k=='C' and seen and estimate<=0
        if a or b or c:
            return 54*h+46
        seen|=estimate>0
    return limit


def rules(p):
    return base(p,response)


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    for k in 'ABC':
        r=b[k][b[k]['sell']<b['D']['sell']]
        cost=np.array([v['debit']*sum(p.rf[v['day']+1:v['day']+1+v['sell']//54]) for v in r])
        extra[k].update(failed=(r['net']<cost).sum(),real=(r['net']-cost).sum()/100)
    return extra
