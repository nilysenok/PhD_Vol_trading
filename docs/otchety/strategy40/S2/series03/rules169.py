"""One reserve for all simultaneously arriving orders."""
from dataclasses import replace
import numpy as np
from k12dev import cap
from book import charge,price
from .rules165 import rules as start,FILES as HISTORY,PAIRS,GROUPS
from .night import info,normal as checks
FILES=(*HISTORY,'rules165.py')


def choose(e,score):
    winner=np.where(e,score,np.inf).argmin(axis=1)
    return e&(np.arange(e.shape[1])==winner[:,None])


def rules(p):
    u=start(p)['B']
    e=u.signal
    n=e.sum(axis=1,keepdims=True)
    p.busy=n[p.first:,0]>1
    cost=np.minimum.reduce([cap(p,k) for k in (46,2,8)])
    masks=[choose(e,u.shock),choose(e,-np.nan_to_num(cost)),e,choose(e,0.)]
    return {k:replace(u,accept=m,weight=1/n.clip(min=1) if k=='C' else 1.)
            for k,m in zip('ABCD',masks)}


def aggregate(p,x,cfg):
    a,b,c=np.zeros((3,len(p.days)),np.int64)
    for r in x[x['q']>0]:
        d=r['day']
        a[d]+=r['debit']
        b[d]+=r['net']
        c[d]+=sum(charge(int(r['q']),price(r['o'],cfg.bp)))
    assert c.max()<=cfg.reserve
    return a,b,c


def detail2(p,b,arr,cfg):
    extra={}
    y,v,_=aggregate(p,b['D'],cfg)
    for k in 'ABCD':
        x,w,c=aggregate(p,b[k],cfg)
        both=np.minimum(x,y)
        diff=both*(w/x.clip(min=1)-v/y.clip(min=1))
        assert not diff[~p.busy].any()
        extra[k]=dict(**info(p,b[k]),equal=[h.sum()/100 for h in np.split(diff,[p.split])],
                      counts=[h.sum() for h in np.split(p.busy&(both>0),[p.split])],
                      many=w[p.busy].sum()/100,maximum=c.max()/100)
    return extra


def power(k,s):
    return min(s['extra'][k]['counts'])>=10
