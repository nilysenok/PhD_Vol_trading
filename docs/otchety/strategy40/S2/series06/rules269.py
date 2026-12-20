"""Only earlier completed sessions define recurring patterns by clock time."""
import numpy as np
from .rules267 import run
from .rules268 import (conditions,detail as history,checks as required,power,MATCH,VARIABLE,
                       PAIRS,GROUPS,SLOTS,FILES as OLD)
FILES=(*OLD,'rules268.py')


def previous(z,t):
    v=np.roll(z,t,0)
    v[:t]=np.nan
    return v


def recurring(p,z):
    recovered=np.logical_or.reduce([p.close[:,:,SLOTS+t]>=p.open[:,:,SLOTS] for t in range(3,9)])
    a=(previous(z,1)<0)&(previous(recovered.astype(float),1)==1)
    w=np.lib.stride_tricks.sliding_window_view(z[:-1],20,axis=0)
    b=np.zeros_like(a)
    b[20:]=((w>0).sum(3)>=13)&(w.sum(3)>0)
    v=sum(p.low[:,:,SLOTS+t]*p.volume[:,:,SLOTS+t] for t in range(-3,3))
    yesterday=previous(v,1)
    c=(previous(v,3)<previous(v,2))&(previous(v,2)<yesterday)&(v<yesterday)
    return a,b,c


def rules(p):
    z,s,_,cases=conditions(p)
    d=cases[0]
    a,b,c=recurring(p,z)
    return run(p,z,s,[d&a,d&b,d&c,d])


def distinct(p,x,y):
    money=np.zeros(2,np.int64)
    def orders(rows):
        return {(r['day'],r['j'],r['buy']):int(r['net']) for r in rows if r['q']}
    left,right=orders(x),orders(y)
    for k in set(left)^set(right):
        money[int(k[0]>=p.split)]+=left.get(k,0)-right.get(k,0)
    return dict(exact=len(set(left)&set(right)),separate=money/100)


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    for k in 'ABC':
        extra[k].update(distinct(p,b[k],b['D']))
    return extra


def checks(k,s):
    return dict(**required(k,s),separate=min(s['base']['extra'][k]['separate'])>0)
