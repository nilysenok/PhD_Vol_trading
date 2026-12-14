"""Движение бумаги после вычитания одновременного рынка."""
from functools import lru_cache

import pandas as pd
import numpy as np

from .krug309_311 import bars,market,signals,warmup,source,regress,run,K,ENDS


def shape(e,n):
    day = e.index.normalize()
    def total(v):
        return v.groupby(day).sum(min_count=24)
    if n==312:
        denom = total(e.abs())
        return total(e).abs()/denom.where(denom>0)
    s = e**2
    denom = total(s)
    if n==313:
        top = s.groupby(day).max()
    elif n==314:
        minute = e.index.hour*60+e.index.minute
        top = total(s.mul((minute-600)/500,axis=0))
    else:
        raise ValueError(n)
    return top/denom.where(denom>0)


def center(a):
    x = a.dropna()
    return x-x.shift(1).rolling(22).mean()


@lru_cache(None)
def data(period,n):
    r = bars(ENDS[period])
    v = shape(r-market(r),n)
    return pd.concat({ticker:center(a) for ticker,a in v.items()},axis=1)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,signals(p,data(period,n)),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'форма остатка бумаги, идея после full и 2019')
