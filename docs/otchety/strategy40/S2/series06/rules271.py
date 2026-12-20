"""One afternoon calendar, no order can execute before its qualifying close."""
from dataclasses import replace
import numpy as np
from .rules268 import (conditions,choose,detail as history,checks as required,power as enough,
                       MATCH,VARIABLE,PAIRS,GROUPS,SLOTS,FILES as OLD)
FILES=(*OLD,'rules268.py')


def queue(y,slot):
    return next((t+1 for t in range(slot+2,43,3) if y[t]<y[slot-1]),0)


def rules(p):
    z,s,_,cases=conditions(p)
    y=p.close
    prior=np.max(y[:,:,1:28],axis=2)
    hit=(y[:,:,1]<y[:,:,0])&np.isfinite(prior)
    events=cases[0]&(SLOTS>=28)&(SLOTS<=37)&hit[:,:,None]
    p.entries={}
    d=choose(p,'D',z,s,events)
    slots=p.entries['D']
    p.entries={k:slots+3*d.signal for k in 'ABCD'}
    a=d.signal&(prior<y[:,:,0])
    c=np.zeros_like(a)
    for i,j in zip(*np.where(d.signal)):
        t=queue(y[i,j],slots[i,j])
        if t:
            p.entries['C'][i,j]=t
            c[i,j]=True
    return dict(A=replace(d,accept=a),B=replace(d,accept=d.signal&~a),C=replace(d,accept=c),D=d)


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    assert np.array_equal(arr['A']['net']+arr['B']['net'],arr['D']['net'])
    assert not (arr['A']['active']&arr['B']['active']).any()
    for k in 'AB':
        hit=b[k]['q']>0
        assert np.array_equal(b[k][hit],b['D'][hit])
    return extra


def checks(k,s):
    return dict(**required(k,s),price=k!='C' or s['base']['extra'][k]['quote']>0)


def power(k,s):
    return enough(k,s) and min(s['extra'][k]['paired'])>=20
