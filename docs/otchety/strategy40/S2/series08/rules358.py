"""Only a completed sale shortens a reservation."""
from .dynamic import (VARIABLE,FILES,PAIRS,GROUPS,MATCH,setup,trade,checks,detail,later,enough as power)


def execute(p,k,i,j,o,q,cost,cfg,limit):
    if k=='X':
        return 224
    t=later(p.n,i,j)
    if t<0:
        if k in 'BU' and not p.close[i+4,j,1]<p.raw[i,j]:
            return 224
        return 440
    if k in 'CV' and p.close[t+1,j,1]<p.close[t+1,j,0]:
        return (t-i+5)*54+8
    return 224


def release(k,a):
    d=int(a['day'])
    if k=='X':
        return d+4
    if k in 'ABC' and a['q']:
        return int(a['sold_at'])//54
    return d+8


def rules(p):
    r=setup(p,execute,release)
    p.raw=r['X'].reference
    return r
