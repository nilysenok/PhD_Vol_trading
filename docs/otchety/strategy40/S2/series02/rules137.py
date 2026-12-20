"""One name, one reserve, two clocks. No same-day reuse after an overnight trade."""
from dataclasses import replace
import numpy as np
from .rules126 import flags
from .rules107 import starts
from .daily import lag
from rules76 import detail
from performance import contrast
FILES=('auction.py','rules126.py','rules107.py','../rules76.py','../rules65.py')
GROUPS=[tuple('ABCDT')]
PAIRS=[('A','D',0.),('B','T',0.),('C','B',0.)]


def rules(p):
    y,z,u=flags(p)
    e=starts(y,p.first)
    p.hold=e
    d=replace(u,signal=e,accept=e,end=43)
    t=replace(u,entry=2)
    b=replace(t,signal=z,accept=z)
    active=z&~e&~(lag(e)==1)
    both=e|active
    return dict(A=replace(d,exit='hold'),B=b,C=replace(u,signal=both,accept=both,exit='hybrid',
                anchor=active.astype(float)),D=d,T=t)


def detail2(p,b,arr,cfg):
    extra=contrast(p,arr['C'],arr['A'],cfg,0,False)
    v=b['B']
    i,j=v['day']+p.first,v['j']
    w=detail(p,dict(A=b['A'],B=b['C']))
    pickup=[]
    for mask in [p.hold[i,j],p.hold[i-1,j],~(p.hold[i,j]|p.hold[i-1,j])]:
        pickup.append(dict(count=(v['q'][mask]>0).sum(),net=v['net'][mask].sum()/100,
                           fee=v['fee'][mask].sum()/100))
    assert b['A']['net'].sum()+v['net'][~(p.hold[i,j]|p.hold[i-1,j])].sum()==b['C']['net'].sum()
    return dict(C_A=extra,rights=w,actions=pickup)
