"""A passive offer following an existing overnight purchase."""
from dataclasses import replace
import numpy as np
from .night import events,starts,order,info
from .rules152 import phases
FILES=('rules152.py','rules139.py')
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def recovery(p):
    z,s,u=phases(np.log(p.close[:,:,45]/p.market[:,45,3,None]),events(p)[0][2])
    return order(p,z,s,starts(p,u[2]))


def rules(p):
    d=recovery(p)
    p.hold=d.signal
    e=d.reference
    original=e/np.exp(d.shock)
    g=np.roll(p.close[:,:,0],-1,axis=0)
    g[-1]=np.nan
    anchors=[original,np.sqrt(original*e),np.where(g<original,np.sqrt(original*g),np.inf)]
    p.prices=dict(zip('ABC',anchors))
    return dict(D=d,**{k:replace(d,exit='offer_am',anchor=a) for k,a in p.prices.items()})


def detail2(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        for field in ('day','j','q','debit','o','buy'):
            assert np.array_equal(x[field],y[field])
        h=x[x['q']>0]
        u=h[h['status']=='offer']
        above=p.open[u['day']+p.first+1,u['j'],u['sell']-54]>u['x']
        i,j=h['day']+p.first,h['j']
        equal=(p.high[i+1,j,1+cfg.delay:8]==p.prices[k][i,j,None]).sum()
        extra[k]=dict(**info(p,x),above=above.sum(),touch=equal,
                      offers=[(u['day']<p.split).sum(),(u['day']>=p.split).sum()])
    return extra


def power(k,s):
    return min(s['extra'][k]['offers'])>=10
