"""Second drop observed before all four purchases."""
from dataclasses import replace
import numpy as np
from series04.rules179 import signal,FILES as PRIOR
from series04.rules181 import lag
from series04.longbook import order,block,GROUPS
from book import charge,price

FILES=(*PRIOR,'../series04/rules179.py','../series04/rules181.py')
PAIRS=[('A','D',0.),('B','A',0.),('C','B',0.)]


def morning(p):
    z,s,u=signal(p)
    e=lag(block(p,u,5))==1
    return replace(order(p,lag(z),lag(s),e,224,2),reference=lag(p.close[:,:,45]))


def rules(p):
    n=morning(p)
    e=n.signal&(p.close[:,:,1]<p.close[:,:,0])
    p.quick=46
    p.early=lambda p,k,i,j,o,q,cfg:k=='D'
    return {k:replace(n,entry=t,signal=e,accept=e) for k,t in zip('ABCD',[2,8,46,2])}


def change(x,y,cfg):
    assert np.array_equal(x['day'],y['day']) and np.array_equal(x['j'],y['j'])
    both=(x['q']>0)&(y['q']>0)
    assert np.array_equal(x['sell'][both],y['sell'][both])
    delta=0
    for a,b in zip(x[both],y[both]):
        q=int(min(a['q'],b['q']))
        delta+=sum(charge(q,price(b['o'],cfg.bp)))-sum(charge(q,price(a['o'],cfg.bp)))
    net=x['net']-y['net']
    return dict(cost=delta/100,amount=(net[both].sum()-delta)/100,other=net[~both].sum()/100)


def detail(p,b,arr,cfg):
    x,y=b['A'],b['D']
    assert np.array_equal(x['q'],y['q'])
    a=x['sell']!=y['sell']
    today=x['net']-x['next_net']-y['net']+y['next_net']
    return dict(A=dict(shift=[(a&v).sum() for v in (x['day']<p.split,x['day']>=p.split)],
                       today=today.sum()/100,future=(x['next_net']-y['next_net']).sum()/100,
                       missed=y['early_miss'].sum()),
                B=change(b['B'],x,cfg),C=change(b['C'],b['B'],cfg))


def power(k,s):
    return k!='A' or min(s['extra'][k]['shift'])>=10
