"""Same-name substitution after actual cash settlement of the first leg."""
from dataclasses import replace
import numpy as np
from book import execute,charge,price
from .rules126 import flags
from .auction import PAIRS,GROUPS
from .legs import fund
FILES=('auction.py','rules126.py','legs.py')


def rules(p):
    y,g,u=flags(p)
    d=replace(u,signal=y,accept=y,anchor=g.astype(float),end=19,budget='legs')
    return {k:d for k in 'ABCD'}


def trade(p,r,cfg):
    d=replace(r['D'],end=10,budget='past',weight=.5)
    def assemble(funds):
        late=execute(p,d,cfg,funds-2,external=True)
        early=execute(p,replace(d,exit='rotate'),cfg,funds-2,external=True)
        assert np.array_equal(early['debit'],late['debit'])
        for x in late[late['q']>0]:
            debit,fee=charge(int(x['q']),price(x['o'],cfg.bp))
            assert 2*(debit+fee)<=funds[x['day'],x['j']]
        def reenter(v,n,start):
            allowed=np.zeros_like(d.signal)
            cash=np.zeros_like(funds)
            for x in v[v['q']>0]:
                a,j=x['day'],x['j']
                if not d.anchor[a+p.first,j] or x['sell']>start+cfg.delay-2:
                    continue
                credit,fee=charge(int(x['q']),price(x['x'],-cfg.bp))
                cash[a,j]=min(int(funds[a,j])*n//2,n*(credit-fee))
                allowed[a+p.first,j]=True
            rule=replace(d,accept=allowed,entry=start,end=19,weight=1.)
            return execute(p,rule,cfg,cash,external=True)
        return dict(A=[late,late],B=[late,early,reenter(early,1,5)],
                    C=[late,late,reenter(late,2,12)],D=[early,early])
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    info={}
    for k in 'BC':
        v=p.legs[k][-1]
        q=v[v['q']>0]
        diff=arr[k]['net']-arr['A']['net']
        info[k]=dict(count=[(q['day']<p.split).sum(),(q['day']>=p.split).sum()],
                     increment=[t.sum()/100 for t in np.split(diff,[p.split])],
                     net=q['net'].sum()/100,fee=q['fee'].sum()/100,cost=q['debit'].sum()/100)
    return info
