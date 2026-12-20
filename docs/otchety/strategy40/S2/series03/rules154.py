"""Beginning, second evening and return to a prior episode."""
from dataclasses import replace
import numpy as np
from series02.daily import lag
from .night import events,starts,order,different,normal as checks
from .rules152 import phases
FILES=('rules152.py','rules139.py')
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def times(low,ok):
    valid=low&ok
    for i in range(1,6):
        valid&=lag(ok,i)==1
    old=np.any([lag(low,i)==1 for i in range(2,6)],axis=0)
    yesterday=lag(low)==1
    return [valid&~yesterday&~old,valid&yesterday&(lag(low,2)==0),valid&~yesterday&old,valid]


def rules(p):
    z,s,u=phases(np.log(p.close[:,:,45]/p.market[:,45,3,None]),events(p)[0][2])
    p.recovery=starts(p,u[2])
    m=times(z<-2.5*s,(s>0)&np.isfinite(z))
    return {k:replace(order(p,z,s,starts(p,e)),exit='morning',anchor=np.zeros_like(z))
            for k,e in zip('ABCD',m)}


def detail2(p,b,arr,cfg):
    extra=different(p,b,arr,cfg)
    for k in 'ABC':
        h=b[k][b[k]['q']>0]
        both=p.recovery[h['day']+p.first,h['j']]
        extra[k].update(recovery=both.sum(),intersect=h['net'][both].sum()/100)
    return extra
