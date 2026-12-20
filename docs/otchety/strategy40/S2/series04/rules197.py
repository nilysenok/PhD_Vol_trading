"""Mark an attempt before looking for price availability at slots 51 or 52."""
from dataclasses import replace
import numpy as np
from .longbook import GROUPS,PAIRS
from .rules193 import rules as fixed,FILES as PRIOR

FILES=(*PRIOR,'rules193.py')


def early(p,key,i,j,opening,q,cfg):
    y=p.close[i,j,50]
    e=p.close[i,j,45]
    if not np.isfinite(y) or key=='D':
        return False
    if key=='A':
        return y>=p.close[i-1,j,45]
    if key=='B':
        return y<=e
    return np.log(y/e)<=-.5*p.daily_scale[i,j]


def rules(p):
    d=fixed(p)['A']
    p.early=early
    p.daily_scale=d.scale
    return {k:replace(d) for k in 'ABCD'}


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k in 'ABC':
        x=b[k]
        for field in ('day','j','q','debit','o','buy'):
            assert np.array_equal(x[field],d[field])
        m=x['early_due']>0
        actual=m&~x['early_miss']
        assert np.array_equal(actual,(x['q']>0)&(x['sell']<54))
        assert np.array_equal(x['net'][~actual],d['net'][~actual])
        extra[k]=dict(orders=m.sum(),miss=x['early_miss'].sum(),executed=actual.sum(),
                      today=(x['net']-x['next_net']-d['net']+d['next_net']).sum()/100,
                      after=(x['next_net']-d['next_net']).sum()/100)
    return extra
