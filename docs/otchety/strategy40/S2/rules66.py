"""One-day loan charge and symmetric gross share caps. No claim of inventory."""
from dataclasses import replace
import numpy as np
from book import Rule, shock, price, cents
from k12dev import M

PAIRS = [('A','U',0.),('B','Z',0.),('C','A',0.)]
GROUPS = [('A','U','B','C')]


def rules(p):
    ref,c = p.open[:,:,1],p.close[:,:,2]
    complete=p.present[:,:,1:3].all(2)
    x,s,l=shock(ref,np.where(complete,c,np.nan))
    r=(s>0) & (x>2*s)
    u=Rule(ref,x,s,l,l,np.full_like(x,np.inf),c,3,9)
    z=np.zeros_like(l)
    cap=lambda events: np.minimum(1., M/(4*events.sum(1,keepdims=True).clip(min=1)))
    return dict(U=u, A=replace(u,weight=cap(l)), B=replace(u,signal=r,accept=r,side=-1,exit='short'),
                C=replace(u,signal=l|r,accept=l|r,side=0,exit='mixed',weight=np.where(r,cap(r),cap(l))),
                Z=replace(u,signal=z,accept=z))


def count_days(p, left, right, negative):
    q=[]
    for b in (left,right):
        x=np.zeros((len(p.days),M))
        use=(b['side']==-1) if negative else (b['side']==1)
        x[b['day'][use],b['j'][use]]=b['q'][use]
        q.append(x)
    active=(q[0]<q[1]).any(axis=1)
    return [active[:p.split].sum(),active[p.split:].sum()]


def cost(p, books, cfg):
    details=dict(long=count_days(p,books['A'],books['U'],False),
                 short=count_days(p,books['C'],books['B'],True))
    for k,b in books.items():
        negative=b['side']==-1
        data=b[negative]
        borrowed=sum(cents(price(v['o'],-cfg.bp)*int(v['q'])/1825) for v in data)
        details[k]=dict(loan=borrowed/100, short_net=data['net'].sum()/100,
                        free=(b['net'].sum()+borrowed)/100)
    return details
