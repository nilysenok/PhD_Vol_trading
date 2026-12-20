"""One initial market-wide episode followed by one optional new night."""
from dataclasses import replace
import numpy as np
from book import execute
from series02.legs import fund
from series02.daily import lag
from .night import events,order,info,scaled
from .rules159 import signal,FILES as HISTORY,GROUPS,PAIRS
FILES=(*HISTORY,'rules159.py','../series02/legs.py')


def masks(n,fall,price):
    initial=np.zeros_like(n)
    free=0
    for i in np.flatnonzero(n[:-4].any(1)):
        if i>=free:
            initial[i]=n[i]
            free=i+5
    later=lag(initial)==1
    other=later.any(1)[:,None]&~later&fall
    same=(lag(initial,3)==1)&(price<lag(price,3))
    return dict(A=other,B=same,C=later,D=initial)


def rules(p):
    z,s,n=signal(p)
    candidates=masks(n,events(p)[0][2],p.close[:,:,45])
    p.reuse=True
    v=replace(order(p,z,s,np.logical_or.reduce(list(candidates.values()))),
              exit='morning',budget='legs',anchor=np.zeros_like(z))
    return {k:replace(v,accept=a) for k,a in candidates.items()}


def trade(p,r,cfg):
    def assemble(money):
        def new(k,fired):
            return execute(p,replace(r[k],budget='past',accept=r[k].accept&fired),cfg,money,True)
        x=new('D',True)
        legs={'D':[x]}
        filled=np.zeros_like(r['D'].signal)
        good=filled.copy()
        d,j=p.first+x['day'],x['j']
        filled[d,j]=x['q']>0
        good[d,j]=(x['net']>0)&(x['next_net']>0)&(x['sell']==55)
        triggers=[lag(filled.any(1))[:,None],lag(filled,3),lag(good)]
        for k,m in zip('ABC',triggers):
            legs[k]=[x,new(k,m==1)]
        return legs
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    out={}
    for k in 'ABC':
        x,y=p.legs[k]
        assert np.array_equal(x,b['D'])
        assert np.array_equal(x['net']+y['net'],b[k]['net'])
        assert not ((x['q']>0)&(y['q']>0)).any()
        u=x[x['q']>0]
        cost=u['debit']*(p.rf[u['day']+2]+p.rf[u['day']+3])/100
        out[k]=dict(**info(p,b[k]),repeat=info(p,y),equal=scaled(y,x,p.split),
                    add=[y['net'][a].sum()/100 for a in (y['day']<p.split,y['day']>=p.split)],
                    counts=[(y['q'][a]>0).sum() for a in (y['day']<p.split,y['day']>=p.split)],
                    cost=[cost[a].sum() for a in (u['day']<p.split,u['day']>=p.split)])
    return out


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(equal=min(t['equal'])>0,add=min(t['add'])>0,
                cost=k!='B' or min(np.subtract(t['add'],t['cost']))>0)


def power(k,s):
    return min(s['extra'][k]['counts'])>=20
