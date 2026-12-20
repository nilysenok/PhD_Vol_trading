"""Normalised prior turnover during two full hours before the order."""
import numpy as np
from k12dev import past
from .night import events,starts,books,filtered,normal
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def ratio(p,a):
    x=(p.low[:,:,a:a+6]*p.volume[:,:,a:a+6]).sum(axis=2)
    return x/past(x,20,40)


def rules(p):
    z,s,e=events(p)[0]
    a,b=ratio(p,34),ratio(p,40)
    live=starts(p,e)&(p.close[:,:,45]<p.close[:,:,39])&np.isfinite(a+b)
    return books(p,z,s,live,[(b<1)&(b<=a),(a>=1)&(b>a),(a<1)&(b>=1)])


def detail2(p,b,arr,cfg):
    extra=filtered(p,b,arr,cfg)
    for k in 'ABC':
        rows=b[k]
        yes=rows['over_in']|rows['over_out']
        extra[k].update(busy=yes.sum(),money=rows['net'][yes].sum()/100,
                        free=rows['net'][~yes].sum()/100)
    return extra


def checks(k,s):
    return dict(**normal(k,s),pressure=s['base']['extra'][k]['free']>0)
