"""Концентрация риска и различие между долями обычной и скачковой частей."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug159_161 import source,warmup,ENDS,K,run
from .krug273_275 import regress
from .state66 import source as raw


def scale(p,n):
    valid = np.isfinite(p.rv)&np.isfinite(p.jump)&p.rv.gt(0)&p.date.ge('2014-01-01')
    valid &= p.jump.between(0,p.rv)
    r = p.loc[valid].pivot(index='date',columns='ticker',values='rv').dropna().sort_index()
    if r.shape[1]!=17:
        raise ValueError('Состав')
    j = p.pivot(index='date',columns='ticker',values='jump').loc[r.index,r.columns]
    v = r.shift().rolling(22).median()
    a = vector((r-j)/v)
    b = vector(j/v)
    if n==339:
        return a
    if n==340:
        return b
    if n==341:
        return tuple(x-y for x,y in zip(b,a))
    raise ValueError(n)


def vector(y):
    w = 1+y.dropna()
    share = w.div(w.sum(axis=1),axis=0)
    local = np.log(17*share)
    d = (share*local).sum(axis=1)/np.log(17)
    return local.mul(0).add(d,axis=0),local,local.mul(d,axis=0)


@lru_cache(None)
def history(period,n):
    return scale(raw(ENDS[period]),n)


def features(p,h,parts):
    index = parts[0].index
    idx = index.searchsorted(p.date,side='left')
    col = parts[0].columns.get_indexer(p.ticker)
    dates = pd.Series(pd.DatetimeIndex([pd.NaT]).append(index)[idx],index=p.index)
    if (col<0).any() or dates.ge(p.date).any():
        raise ValueError('Состав или дата')
    x = np.zeros((len(p),3))
    ok = idx>=h
    for i,part in enumerate(parts):
        x[ok,i] = part.rolling(h).mean().to_numpy()[idx[ok]-1,col[ok]]
    return p.assign(source_date=dates),x.clip(-2,2)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,history(period,n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'концентрация риска, после full и 2019')
