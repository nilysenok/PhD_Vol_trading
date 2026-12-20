"""Wait until next morning to buy the same names. Match by decision day."""
from dataclasses import replace
import numpy as np
from .night import events,starts,order,info
from series02.daily import lag
GROUPS=list(zip('ABC','DTU'))
PAIRS=[(k,d,0.) for k,d in GROUPS]


def rules(p):
    p.hold=np.ones_like(p.present[:,:,0])
    result={}
    for (a,d),(z,s,e) in zip(GROUPS,events(p)):
        row=order(p,z,s,starts(p,e))
        result[a]=row
        shifted=lag(row.signal)==1
        result[d]=replace(row,entry=1,end=8,exit='target',signal=shifted,accept=shifted,
                          reference=lag(row.reference),anchor=lag(row.anchor),shock=lag(z),scale=lag(s))
    return result


def compare(x,y,split):
    assert np.array_equal(x['day']+1,y['day']) and np.array_equal(x['j'],y['j'])
    left,right=x['q']>0,y['q']>0
    both=left&right
    assert np.array_equal(x['x'][both],y['x'][both])
    cash=np.minimum(x['debit'],y['debit'])
    daily=(x['net']/x['debit'].clip(min=1)-y['net']/y['debit'].clip(min=1))*cash
    groups=[x['day']<split,x['day']>=split]
    return dict(paired=[(both&v).sum() for v in groups],equal=[daily[v].sum()/100 for v in groups],
                only=[(left&~right).sum(),(right&~left).sum()],
                single=[x['net'][~right].sum()/100,y['net'][~left].sum()/100])


def detail2(p,b,arr,cfg):
    return {k:dict(**info(p,b[k]),**compare(b[k],b[d],p.split)) for k,d in GROUPS}


def power(k,s):
    return min(s['extra'][k]['paired'])>=20


def checks(k,s):
    return dict(equal=min(s['base']['extra'][k]['equal'])>0)
