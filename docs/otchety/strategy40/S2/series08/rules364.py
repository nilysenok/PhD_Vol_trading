"""A second daytime event is observed before any order on the same opening."""
from decimal import Decimal
import numpy as np
from book import cents,charge,price
from . import horizon
from .horizon import FILES,VARIABLE,GROUPS,trade,condition_power as power,condition_checks as checks
from .horizon import CONDITIONAL as PAIRS


def hit(p,i,j):
    return next(((h,int(p.entries['X'][i+h,j])) for h in range(4,8) if p.daytime[i+h,j]),None)


def option(p,k,i,j,o,q,cost,cfg):
    found=hit(p,i,j)
    if found:
        h,t=found
        if k=='A':
            return 54*h+t+cfg.delay
        if k=='B':
            return 54*(h+1)+2
        if p.close[i+h,j,t+2]>=p.close[i+h,j,t-1]:
            return 54*h+t+3+cfg.delay
    return 440


def rules(p):
    r=horizon.run(p,horizon.conditional(option))
    p.daytime=r['X'].signal
    return r


def detail(p,b,arr,cfg):
    z=horizon.detail(p,b,arr,cfg)
    ref={(r['day'],r['j']):r for r in b['X']}
    for k in 'ABCU':
        v=np.zeros((2,7),np.int64)
        for x in b[k]:
            if not x['q'] or x['nday']>=0:
                continue
            d,j=int(x['day']),x['j']
            i=p.first+d
            event=hit(p,i,j)
            if event:
                h,t=event
                y=ref[d+h,j]
                assert y['buy']==t+cfg.delay
                mark=cents(Decimal(str(p.close[i+h,j,t-1]))*int(x['q']))-sum(charge(int(x['q']),price(x['o'],cfg.bp)))
                v[int(d>=p.split)]+=[1,mark,x['net']-mark,int(y['q']>0),y['net'],y['debit'],y['over_in']]
        z[k].update(repeated=v/[1,100,100,1,100,100,1])
    return z
