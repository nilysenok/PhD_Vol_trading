"""Capacity of the frozen price band on the same calendar."""
from dataclasses import replace
import numpy as np
from k12dev import cap,past,M
import rules60
import rules90
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def priority(e,r):
    allowed=e&np.isfinite(r)
    mask=np.zeros_like(e)
    days=np.where(allowed.any(1))[0]
    mask[days,np.where(allowed,r,np.inf)[days].argmin(1)]=True
    return mask


def rules(p):
    d=rules90.rules(p)['A']
    r=past(np.log(p.high[:,:,3]/p.low[:,:,3]),20,40)
    liquid=np.minimum(cap(p,3),cap(p,9))>=100_000_000/M
    return dict(A=replace(d,accept=priority(d.signal,r)),B=replace(d,budget='split'),
                C=replace(d,weight=np.where(liquid,1.,.25)),D=d)


def trade(p,r,cfg):
    items=dict(r,B=r['C'],C=r['B'])
    b,parts=rules60.trade(p,items,cfg)
    return dict(b,B=b['C'],C=b['B']),parts
