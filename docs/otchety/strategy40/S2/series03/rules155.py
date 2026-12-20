"""One night across stocks. Ex-ante congestion, whole-episode attribution."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from .night import events,starts,books,info,normal
FILES=('../rules81.py',)
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def one(e,g):
    v=e.copy()
    for sector in SECTORS:
        ids=sorted(NAMES.index(h) for h in sector.split())
        best=np.argmin(np.where(e[:,ids],g[:,ids],np.inf),axis=1)
        v[:,ids]&=np.arange(len(ids))==best[:,None]
    return v


def rules(p):
    z,s,u=events(p)[0]
    e=starts(p,u)
    n=e.sum(axis=1,keepdims=True)
    g=z/np.where(s>0,s,np.nan)
    r=books(p,z,s,e,[n<=2,e,one(e,g)])
    r['B']=replace(r['B'],weight=1/n.clip(min=1))
    p.busy=n[p.first:,0]>2
    return r


def aggregate(p,x):
    a,b=[np.zeros(len(p.days),np.int64) for _ in range(2)]
    np.add.at(a,x['day'],x['debit'])
    np.add.at(b,x['day'],x['net'])
    return a,b


def detail2(p,b,arr,cfg):
    extra={}
    y,v=aggregate(p,b['D'])
    for k in 'ABCD':
        x,w=aggregate(p,b[k])
        diff=np.minimum(x,y)*(w/x.clip(min=1)-v/y.clip(min=1))
        extra[k]=dict(**info(p,b[k]),equal=[h.sum()/100 for h in np.split(diff,[p.split])],
                      many=w[p.busy].sum()/100,few=w[~p.busy].sum()/100,
                      worst=[str(p.days[w.argmin()].date()),w.min()/100])
    return extra


def checks(k,s):
    t=s['base']
    a,v=t['arms'],t['extra']
    return dict(**normal(k,s),peak=v[k]['peak']<v['D']['peak'],
                risk=a[k]['drawdown_pct']<a['D']['drawdown_pct'])
