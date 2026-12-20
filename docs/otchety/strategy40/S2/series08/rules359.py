"""Only the cause of an unsuccessful first order may shorten the ban."""
from .dynamic import (VARIABLE,FILES,MATCH,setup,trade,checks,changes,coverage,enough,detail as summary)

KEYS='ABCTUX'
PAIRS=[(k,'T',0.) for k in 'ABC']
GROUPS=[(k,) for k in KEYS]


def execute(p,k,i,j,o,q,cost,cfg,limit):
    return 224 if k=='X' or p.n[i:i+4,j].any() else 440


def release(k,a):
    d=int(a['day'])
    if k=='X':
        return d+4
    if k=='U':
        return d+8
    if a['q']:
        return int(a['sold_at'])//54
    if k=='A' and a['status'] in ('no_budget','sub_lot'):
        return d+4
    if k=='C' or (k=='B' and a['status']=='guard'):
        return d
    return d+8


def rules(p):
    return setup(p,execute,release,KEYS)


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg,PAIRS)
    for k in 'ABCT':
        z[k]['fixed']=changes(p,b[k],b['U'],cfg)
    return z


def power(k,s):
    return enough(k,s,PAIRS) and coverage(s,'U')
