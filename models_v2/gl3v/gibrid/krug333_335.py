"""Память на трёх раздельных интервалах с медленным убыванием весов."""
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
    if n==333:
        y = np.log1p((r-j)/v)
    elif n==334:
        y = np.log1p(j/v)
    elif n==335:
        z = np.log(r/v)
        y = z.sub(z.median(axis=1),axis=0)
    else:
        raise ValueError(n)
    return (y-y.shift().rolling(252).median()).dropna()


@lru_cache(None)
def history(period,n):
    return scale(raw(ENDS[period]),n)


def memory(p,h,y):
    idx = y.index.searchsorted(p.date,side='left')
    dates = pd.Series(pd.DatetimeIndex([pd.NaT]).append(y.index)[idx],index=p.index)
    col = y.columns.get_indexer(p.ticker)
    if (col<0).any() or dates.ge(p.date).any():
        raise ValueError('Состав или дата')
    result = np.zeros((len(p),3))
    for k,(lo,hi) in enumerate(((1,5),(6,22),(23,252))):
        age = np.arange(lo,hi+1)
        w = (age+h)**(-.5)
        ok = idx>=hi
        for i in np.array_split(np.flatnonzero(ok),16):
            if len(i):
                values = y.to_numpy()[idx[i,None]-age,col[i,None]]
                result[i,k] = (values*w).sum(axis=1)/w.sum()
    return p.assign(source_date=dates),result.clip(-2,2)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = memory(p,h,history(period,n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'степенная память, после full и 2019')
