"""One evening window after a rise, a round trip or no recovery."""
import numpy as np
from series02.daily import lag
from .late import build,fall,details,common_checks,coverage,FILES,VARIABLE,MATCH
GROUPS=[tuple('ABCU'),tuple('XD')]
PAIRS=[(k,'U',0.) for k in 'ABC']


def masks(p):
    u=fall(p,43,46)
    a=p.close[:,:,42]
    e=p.close[:,:,45]
    y=lag(e)
    good=u&p.present[:,:,1:43].all(2)
    return dict(A=good&(a>p.open[:,:,1]),
                B=good&(p.close[:,:,1:42].min(2)<y)&(a>=y)&(e<y),
                C=good&(p.high[:,:,1:43].max(2)<y),U=u)


def rules(p):
    return build(p,{46:masks(p)})


def detail(p,b,arr,cfg):
    return details(p,b,cfg,PAIRS)


def power(k,s):
    return coverage(s,'U')


def checks(k,s):
    return dict(**common_checks(k,s),concentration=min(s['base']['extra'][k]['cut'])>0)
