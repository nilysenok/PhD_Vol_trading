"""Раздельные окна по объединённым датам созревших целей."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug150_152 import K,ENDS
from .krug159_161 import source
from .krug165_167 import slopes
from .krug186_188 import apply
from .g005_outputs import run


def histories(frames):
    key = ['ticker','tp']
    z,rv = {},{}
    for h,p in frames.items():
        if p.duplicated(key).any() or not p.tp.gt(p.date).all():
            raise ValueError('Ключ или хронология')
        v = p.set_index(key)
        rv[h] = v.rv
        z[h] = np.log(v.rv/v.H152_P22).clip(-2,2)
    y = pd.concat(rv,axis=1)
    if not y.max(axis=1).eq(y.min(axis=1)).all():
        raise ValueError('Разные цели')
    return pd.concat(z,axis=1).sort_index()


def align(p,d,n):
    x = np.zeros((len(p),3))
    for ticker,idx in p.groupby('ticker').indices.items():
        if ticker not in d.index.levels[0]:
            continue
        v = d.loc[ticker]
        pos = v.index.searchsorted(p.date.iloc[idx],side='left')
        if n==201:
            vals = (v[1],v[5],v[22])
        elif n==202:
            vals = (v[1]-v[5],v[5]-v[22],v[1]-v[22])
        else:
            vals = (v.clip(lower=0).min(axis=1,skipna=False),)*3
        for c,(lag,width) in enumerate(((0,5),(5,17),(22,41))):
            a = vals[c].rolling(width,1).mean().fillna(0.).to_numpy()
            x[idx,c] = np.r_[0.,a][np.maximum(0,pos-lag)]
    return x


@lru_cache(None)
def history(period):
    return histories({h:source(period,h) for h in (1,5,22)})


def warmup():
    for period in ENDS:
        history(period)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = align(p,history(period),n)
    result = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':apply(p,j)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'непересекающиеся окна, идея после full и 2019')
