"""One buy, four consecutive windows and their reconciliation to eight nights."""
import numpy as np
from .horizon import (VARIABLE,GROUPS,CONDITIONAL as PAIRS,trade,detail as summary,pairs,
                      conditional,run,condition_power as power,condition_checks as checks)
from .rules372 import widen,FILES as OLD

FILES=(*OLD,'rules372.py')


def option(p,k,i,j,o,q,cost,cfg):
    return {'A':424,'B':433,'C':478}[k]


def rules(p):
    return widen(run(p,conditional(option)))


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg)
    path='TABUC'
    for earlier,later in zip(path,path[1:]):
        z[later]['step']=pairs(p,b[later],b[earlier])
    v=np.zeros((2,4))
    a,y=b['A'],b['B']
    for x,r in zip(a,y):
        if not x['q'] or x['nday']>=0:
            continue
        d=int(x['day'])
        assert x['sell']//54==7 and r['sell']//54==8
        cost=p.rf[d+8]*x['debit']
        final=int(r['future_net'][7])
        evening=int(r['net']-x['net'])-final
        v[int(d>=p.split)]+=[1,evening/100,final/100,cost/100]
    assert np.allclose(v[:,1]+v[:,2],z['B']['step']['profit'])
    assert np.allclose(sum(np.array(z[k]['step']['profit']) for k in path[1:]),z['C']['profit'])
    z['B']['last']=v
    return z
