"""Missing evening during a hold leads to a sale request independent of future bars."""
from dataclasses import replace
import numpy as np
from .longbook import block,order,GROUPS,PAIRS
from .rules180 import scale,normalized
from .rules181 import week,lag

FILES=('rules180.py','rules181.py')
MATCH=False


def decisions(p,e):
    y=p.close[:,:,45]
    complete=p.present[:,:,1:53].all(2)
    a=np.isfinite(y)
    b=np.ones_like(e)
    for h in range(1,6):
        a&=np.isfinite(lag(y,h))
        b&=lag(complete,h)==1
    b|=(lag(complete)==1)&p.present[:,:,1:46].all(2)
    due=np.full(e.shape,278)
    for i,j in zip(*np.where(e)):
        missing=np.flatnonzero(~np.isfinite(y[i+1:i+5,j]))
        if len(missing):
            due[i,j]=54*(missing[0]+1)+46
    return a,b,due


def rules(p):
    z,s,u=week(p)[0]
    e=block(p,u,5)
    d=order(p,z,s,e,278)
    p.search_forward=True
    a,b,v=decisions(p,e)
    return dict(A=replace(d,accept=e&a),B=replace(d,accept=e&b),C=replace(d,anchor=v),D=d)


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k in 'AB':
        x=b[k]
        m=x['q']>0
        assert np.array_equal(x[m],d[m])
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,d)),omitted=d['net'][~m].sum()/100)
    x=b['C']
    assert np.array_equal(x['q'],d['q'])
    a=(x['q']>0)&(x['due']<278)
    extra['C']=dict(attempts=a.sum(),absent=(a&(x['sell']>x['due'])).sum(),
                    forward=(a&(x['sell']//54>x['due']//54)).sum())
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(adjusted=min(t['equal' if k=='C' else 'comparison'])>0)
