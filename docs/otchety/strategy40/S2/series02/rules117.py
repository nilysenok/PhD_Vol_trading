"""Closing evidence and a strictly traded-through sell limit."""
from dataclasses import replace
import numpy as np
from book import charge,price
from .rules115 import rules as prior
from .auction import PAIRS,GROUPS

FILES=('auction.py','rules115.py')


def rules(p):
    u=prior(p)['C']
    d=replace(u,signal=u.accept)
    q=np.sqrt(d.reference*d.anchor)
    return dict(A=replace(d,target=q),B=replace(d,target=q,exit='offer'),
                C=replace(d,target=np.sqrt(d.reference*p.close[:,:,1]),exit='confirm'),D=d)


def detail2(p,b,arr,cfg):
    info={}
    for k in 'ABC':
        rows=b[k]
        yes=rows[(rows['q']>0)&(rows['sell']<10)]
        info[k]=[(yes['day']<p.split).sum(),(yes['day']>=p.split).sum()]
    same=earlier=extra=delta=0
    for v in b['B'][b['B']['q']>0]:
        i,j,t,q=v['day']+p.first,v['j'],v['buy'],int(v['q'])
        goal=np.sqrt(p.close[i-1,j,51]*p.close[i,j,0])
        h=p.high[i,j,t:10]
        same+=int((h[1+cfg.delay:]==goal).any())
        earlier+=int(h[0]>=goal)
        if v['status']!='offer' and (h>=goal).any():
            extra+=1
            u,f=charge(q,price(goal,0))
            z,c=charge(q,price(v['x'],-cfg.bp))
            delta+=u-f-z+c
    info['touch']=dict(equal=same,buy=earlier,extra=extra,change=delta/100)
    return info
