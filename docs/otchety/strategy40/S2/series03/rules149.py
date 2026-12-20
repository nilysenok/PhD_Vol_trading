"""One fixed threshold for four observations of a completed bar."""
from dataclasses import replace
import numpy as np
from k12dev import past
from series02.daily import lag
from .night import events,starts,order,different,normal
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def rules(p):
    z,s,_=events(p)[0]
    h,l,c=[v[:,:,45] for v in (p.high,p.low,p.close)]
    b=np.minimum(0,past(z,60,120)-2*s)
    rows={}
    for k,v in zip('ABCD',[(h+l+c)/3,(h+l)/2,h,c]):
        x=np.log(v/lag(c))
        a=order(p,x,s,starts(p,(x<b)&(s>0)))
        rows[k]=replace(a,exit='morning',anchor=np.zeros_like(z))
    return rows


def detail2(p,b,arr,cfg):
    extra=different(p,b,arr,cfg)
    extra['A']['changes']=[x.sum() for x in np.split(arr['A']['q']!=arr['B']['q'],[p.split])]
    return extra


def checks(k,s):
    return dict(**normal(k,s),delay_net=min(s['late']['arms'][k]['halves'])>0)
