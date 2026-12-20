"""A single decision time against volume-weighted reference prices."""
from dataclasses import replace
import numpy as np
from k12dev import past
from series02.daily import lag
from .night import starts,order,different,normal,scaled
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def levels(p):
    u=sum(v[:,:,19:40] for v in (p.high,p.low,p.close))/3.
    q=p.volume[:,:,19:40]
    num,den=(u*q).sum(2),q.sum(2)
    def five(x):
        return x+sum(lag(x,i) for i in [1,2,3,4])
    m=np.median(p.volume[:,:,1:21],axis=2)
    remove=np.where(q>=m[:,:,None],np.arange(q.shape[2]),-1).max(2)
    w=np.where(np.arange(q.shape[2])==remove[:,:,None],0,q)
    c=np.where(np.isfinite(m),(w*u).sum(2)/w.sum(2),np.nan)
    return [num/den,five(num)/five(den),c,u.mean(2)]


def rules(p):
    marks=[]
    ok=np.ones_like(p.present[:,:,0])
    for q in levels(p):
        z=np.log(p.close[:,:,45]/q)
        s=past(z,60,120,mad=True)
        marks.append((z,s,(z<0)&(z<past(z,60,120)-2*s)))
        ok&=(s>0)&np.isfinite(z)
    return {k:replace(order(p,z,s,starts(p,ok&e)),exit='morning',anchor=np.zeros_like(z))
            for k,(z,s,e) in zip('ABCD',marks)}


def detail2(p,b,arr,cfg):
    v=different(p,b,arr,cfg)
    v['C']['against']=scaled(b['C'],b['A'],p.split)
    changed=arr['C']['q']!=arr['A']['q']
    v['C']['changes']=[x.sum() for x in np.split(changed,[p.split])]
    return v


def checks(k,s):
    t=normal(k,s)
    if k=='C':
        t['last']=min(s['base']['extra'][k]['against'])>0
    return t


def power(k,s):
    return k!='C' or min(s['extra'][k]['changes'])>=10
