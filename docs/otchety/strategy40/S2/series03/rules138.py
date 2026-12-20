"""Day of the shock, identical purchase, different exits."""
from dataclasses import replace
import numpy as np
from .night import events,starts,order,info
GROUPS=list(zip('ABC','DTU'))
PAIRS=[(k,d,0.) for k,d in GROUPS]


def rules(p):
    p.hold=np.ones_like(p.present[:,:,0])
    result={}
    for (a,d),(z,s,e) in zip(GROUPS,events(p)):
        row=order(p,z,s,starts(p,e))
        result[a],result[d]=row,replace(row,exit='target')
    return result


def detail2(p,b,arr,cfg):
    extra={}
    for a,d in GROUPS:
        for f in ('q','buy','debit','o','limit','day','j'):
            assert np.array_equal(b[a][f],b[d][f])
        extra[a]=info(p,b[a])
        extra[a]['before']=extra[a]['first']-b[d]['net'].sum()/100
    return extra
