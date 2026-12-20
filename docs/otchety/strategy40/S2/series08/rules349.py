"""First intraday purchase at one of four preassigned times on day four."""
import numpy as np
from series07.orders import compare
from .rules348 import setup,source,block,evening,pairs,bridge,VARIABLE,coverage,FILES as OLD

FILES=(*OLD,'rules348.py')
PAIRS=[(k,'L',0.) for k in 'ABC']
GROUPS=[tuple(g) for g in ('A','B','C','L','TU','X')]
SLOTS=dict(A=2,B=25,C=51,L=8)


def rules(p):
    return setup(p,*source(p),block(p,evening(p)[2],5),SLOTS,False)


def detail(p,b,arr,cfg):
    extra={'U':pairs(p,b['U'],b['T'])}
    y=b['L']
    for k in 'ABC':
        x=b[k]
        ok=~(x['over_in']|x['over_out']|y['over_in']|y['over_out'])
        extra[k]=dict(**compare(p,x,y,cfg),bridge=bridge(p,x,b['U'],b['T'],cfg),
                      no_pressure=compare(p,x[ok],y[ok],cfg))
    return extra


def checks(k,s):
    return dict(price=min(s['base']['extra'][k]['quote'])>0)


def power(k,s):
    return coverage(s,'TUXL') and min(s['extra'][k]['shifted'])>=20
