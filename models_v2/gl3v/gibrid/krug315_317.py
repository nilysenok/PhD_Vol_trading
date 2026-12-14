"""Иерархическая оценка обычной части, частоты и тяжести скачка."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .jump_input315 import target,raw
from .krug150_152 import sums
from .krug159_161 import source,warmup,ENDS,K,run
from .krug186_188 import apply


@lru_cache(None)
def synchronous(period):
    p = raw(ENDS[period])
    valid = np.isfinite(p.rv)&np.isfinite(p.jump)
    hit = (p.rv.gt(0)&p.jump.ge(p.rv/2)).astype(float).where(valid)
    return hit.groupby(p.date).sum(min_count=17).dropna().sort_index()


def groups(p,n,period):
    state = p.state.to_numpy(int)
    if n==315:
        return state&1,state&3,state&2
    if n==316:
        count = synchronous(period)
        idx = count.index.searchsorted(p.date,side='left')
        t = np.r_[4,np.digitize(count,[1,2,6])][idx]
        return t,t*4+(state&3),t
    if n==317:
        return state&3,state,state&4
    raise ValueError(n)


def pooled(p,y,mask,prior,key):
    terms = dict(y=y,N=1.)
    total,count = sums(p,terms,mask=mask)
    a = (total+17*prior)/(count+17)
    subtotal,subcount = sums(p,terms,(key,),mask)
    g = (subtotal+17*a)/(subcount+17)
    local,num = sums(p,terms,('ticker',key),mask)
    return {k:(local+k*g)/(num+k) for k in K}


def components(p,jump):
    z = jump>0
    q = p.assign(universe=0)
    for name,key,y,mask,prior in [('normal','gC',(p.rv-jump)/p.H152_P22,None,1.),
                                  ('prob','gP',z.astype(float),None,0.),
                                  ('sizeJ','gS',jump/p.H152_P22,z,0.)]:
        yield name,pooled(q,y,mask,prior,key)
        yield name+'0',pooled(q,y,mask,prior,'universe')


def estimate(p,jump,n):
    values = dict(components(p,jump))
    out = {}
    for k in K:
        q = p.assign(**{key:value[k] for key,value in values.items()})
        a = q.normal+q.prob*q.sizeJ
        b = q.normal0+q.prob0*q.sizeJ0
        j = np.log(a/b).clip(-np.log(2),np.log(2))
        out[f'P{k}'] = q.assign(B=j,**{f'H{n}_P{k}':apply(q,j)})
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    c,z,s = groups(p,n,period)
    return estimate(p.assign(gC=c,gP=z,gS=s),target(p),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'частота и размер скачка, идея после full и 2019')
