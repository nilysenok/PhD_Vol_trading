"""Индивидуальный отклик на отклонение от обычного прогноза."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .g005_outputs import DATA,run
from .krug150_152 import K,sums,ENDS


def levels(p):
    if not p.tp.gt(p.date).all() or p.duplicated(['ticker','tp']).any():
        raise ValueError('Хронология')
    data = np.log(p[['L','f_harj']].to_numpy())
    out = np.zeros_like(data)
    for idx in p.groupby('ticker').indices.values():
        u = idx[np.argsort(p.tp.to_numpy()[idx])]
        size = np.searchsorted(p.tp.to_numpy()[u],p.date.to_numpy()[idx])
        start = np.maximum(0,size-63)
        a = np.vstack((np.zeros(2),data[u].cumsum(axis=0)))
        mean = (a[size]-a[start])/np.maximum(1,size-start)[:,None]
        out[idx] = np.where(size[:,None]>0,data[idx]-mean,0.)
    return np.clip(out,-2.,2.).T


@lru_cache(None)
def source(period,h):
    p = pd.read_parquet(DATA/f'krug_152/H152_P22_{period}_h{h}.parquet')
    z,zk = levels(p)
    return p.assign(z=z,zK=zk)


def warmup():
    for period in ENDS:
        for h in (1,5,22):
            source(period,h)


def effects(p,n):
    if n==156:
        xs = [p.z]
    elif n==157:
        xs = [p.z.clip(upper=0),p.z.clip(lower=0)]
    else:
        xs = [(p.z-p.zK).clip(-2,2)]
    e = (p.rv/p.H152_P22).clip(1/8,8)-1
    out = {k:np.zeros(len(p)) for k in K}
    for x in xs:
        terms = dict(g=x*e,v=x*x)
        g,v = sums(p,terms)
        gi,vi = sums(p,terms,('ticker',))
        for k in K:
            out[k] += x.to_numpy()*(gi+k*g/(v+17))/(vi+k)
    return {k:b.clip(-np.log(2),np.log(2)) for k,b in out.items()}


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return {f'P{k}':p.assign(B=b,**{f'H{n}_P{k}':p.H152_P22*np.exp(b)})
            for k,b in effects(p,n).items()}


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'индивидуальный отклик на уровень, идея после full и 2019')
