"""One fixed deadline for the original weekly event, five purchase times."""
import numpy as np
import pandas as pd
from dataclasses import replace
from book import charge,price
from .longbook import order,PAIRS
from .rules181 import lag
from .rules184 import source,compare,FILES as PRIOR

FILES=(*PRIOR,'rules184.py')
GROUPS=[tuple('ABCDU')]


def rules(p):
    z,s,u=source(p)
    d=order(p,z,s,u,278)
    t=replace(order(p,lag(z),lag(s),lag(u)==1,224,1),reference=lag(p.close[:,:,45]))
    return dict(A=replace(d,entry=47),B=t,C=replace(t,entry=2),D=d,U=replace(t,entry=8))


def late(p,v):
    use=(p.days.year>=2019)&~p.days.isin(pd.to_datetime(['2020-03-19','2020-03-20','2020-03-24']))
    return v[use].sum()/100


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABCU':
        x,y=b[k],b['D']
        assert np.array_equal(x['j'],y['j'])
        t=compare(p,x,y)
        shared=0
        for a,d in zip(x,y):
            q=int(min(a['q'],d['q']))
            if q>0:
                shared+=sum(charge(q,price(d['o'],cfg.bp)))-sum(charge(q,price(a['o'],cfg.bp)))
        extra[k]=dict(**t,cost=shared/100,amount=t['matched']-shared/100,
                      remaining=late(p,arr[k]['net']))
    extra['D']=dict(remaining=late(p,arr['D']['net']))
    return extra


def checks(k,s):
    return dict(march=all(s[h]['extra'][k]['remaining']>0 for h in ('base','late')))
