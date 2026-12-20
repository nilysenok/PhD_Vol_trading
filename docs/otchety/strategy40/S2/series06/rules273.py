"""Confirm deceleration only after the second full interval."""
import numpy as np
from book import charge,price
from .rules267 import moves
from .rules272 import (filter_first,conditions,detail as history,checks,power,MATCH,VARIABLE,
                       PAIRS,GROUPS,SLOTS,FILES as OLD)
FILES=(*OLD,'rules272.py')


def deceleration(z,w,low,v,y,bar):
    a=(w>z)&(v[...,3:].sum(-1)>v[...,:3].sum(-1))
    u,r=bar[...,4],bar[...,5]
    b=(u<0)&(r<0)&(r*v[...,4]>u*v[...,5])
    trough=low==low.min(-1,keepdims=True)
    peak=v==v.max(-1,keepdims=True)
    joint=(trough&peak).argmax(-1)
    c=(trough&peak).any(-1)&(trough.sum(-1)==1)&(peak.sum(-1)==1)&(joint<5)
    c&=((np.diff(y,axis=-1)>0)|(np.arange(5)<joint[...,None])).all(-1)
    return a,b,c


def rules(p):
    z,s,_,cases=conditions(p)
    w=moves(p,SLOTS+3)
    ix=SLOTS[:,None]+np.arange(6)
    low=p.low[:,:,ix]
    y=p.close[:,:,ix]
    stats=deceleration(z,w,low,low*p.volume[:,:,ix],y,np.log(y/p.open[:,:,ix]))
    books=filter_first(p,z,s,cases[0]&(w<0),stats)
    for k in books:
        p.entries[k]+=3*books[k].signal
    return books


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    for k,x in b.items():
        gain=np.zeros(2,np.int64)
        count=np.zeros(2,int)
        for r in x[x['q']>0]:
            o=p.open[r['day']+p.first,r['j'],r['buy']-3]
            if np.isfinite(o):
                i=int(r['day']>=p.split)
                gain[i]+=sum(charge(int(r['q']),price(o,cfg.bp)))-sum(charge(int(r['q']),price(r['o'],cfg.bp)))
                count[i]+=1
        extra[k].update(deferred=gain/100,prior_price=count)
    return extra
