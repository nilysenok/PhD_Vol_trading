"""The first next-session opening, the second one and the one after an hour."""
import numpy as np
from .orders import source,coverage,FILES,VARIABLE
from .across import move,parts
GROUPS=[tuple('ABCDTU')]
PAIRS=[(k,'U',0.) for k in 'ABC']


def rules(p):
    src,h=source(p)
    return move(p,src,dict(A=1,B=2,C=8,D=h,T=h,U=46),dict.fromkeys('ABC',1))


def detail(p,b,arr,cfg):
    return parts(p,b,arr,cfg,PAIRS)


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'DTU') and min(t['changes'])>=10


def checks(k,s):
    t=s['base']
    z=t['extra'][k]
    return dict(price=min(z['quote'])>0,initial=min(z['original']['scaled'])>0,
                immediate=min(np.subtract(t['arms'][k]['halves'],t['arms']['T']['halves']))>0)
