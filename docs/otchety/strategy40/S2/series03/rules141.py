"""Known staggered exposure with symmetrical event contrasts."""
from dataclasses import replace
import numpy as np
from k12dev import past
from .night import events,order,filtered,normal,scaled
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def rules(p):
    z,s,fall=events(p)[0]
    m=past(z,60,120)
    d=np.arange(len(z))[:,None]-p.first
    phase=d+2*np.arange(z.shape[1])
    schedule=(phase%5==0)&(d>=0)&(d<len(p.days)-1)&(s>0)&np.isfinite(z)
    r=replace(order(p,z,s,schedule),exit='morning',anchor=np.zeros_like(z))
    return {k:replace(r,accept=schedule&w) for k,w in zip('ABCD',
        (fall,(z>0)&(z>m+2*s),(abs(z-m)<=s)&(phase%25==0),schedule))}


def detail2(p,b,arr,cfg):
    extra=filtered(p,b,arr,cfg)
    extra['A']['against']=scaled(b['A'],b['B'],p.split)
    return extra


def checks(k,s):
    result=normal(k,s)
    if k=='A':
        result['asymmetry']=min(s['base']['extra'][k]['against'])>0
    return result
