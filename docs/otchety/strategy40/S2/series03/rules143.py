"""Chronology of intraday minima relative to pre-orders."""
import numpy as np
from k12dev import past
from series02.daily import lag
from .night import events,starts,books,layers as detail2,strength as power,band_check as checks
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def labels(l,m,n,h,previous):
    old=np.minimum(l,m)
    recovered=h>=np.sqrt(previous*old)
    return [(n<old)&~recovered,l<=np.minimum(m,n),(n<old)&recovered]


def rules(p):
    z,s,e=events(p)[0]
    l,m,n=[p.low[:,:,a:b].min(axis=2) for a,b in [(1,13),(13,40),(40,46)]]
    active=starts(p,e)&np.isfinite(l+m+n)
    p.layer=z<past(z,60,120)-3*s
    return books(p,z,s,active,labels(l,m,n,p.close[:,:,39],lag(p.close[:,:,45])))
