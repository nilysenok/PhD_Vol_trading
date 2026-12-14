"""Динамика прогнозов одной прошедшей цели."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug150_152 import K,ENDS
from .krug159_161 import source
from .krug165_167 import slopes
from .krug186_188 import apply
from .g005_outputs import run


def triples(frames):
    key = ['ticker','tp']
    cols = ['date','rv','H152_P22']
    p = pd.concat([frames[h].set_index(key)[cols].add_suffix(str(h)) for h in (1,5,22)],
                  axis=1,join='inner').sort_index().reset_index()
    if not (p.date22.lt(p.date5)&p.date5.lt(p.date1)&p.date1.lt(p.tp)).all():
        raise ValueError('Порядок горизонтов')
    for h in (5,22):
        np.testing.assert_array_equal(p.rv1,p[f'rv{h}'])
    a = np.log(p.H152_P225/p.H152_P2222).clip(-2,2)
    b = np.log(p.H152_P221/p.H152_P225).clip(-2,2)
    e = np.log(p.rv1/p.H152_P221).clip(-2,2)
    return p[key].assign(a=a,b=b,e=e)


def align(p,d,n):
    x = np.zeros((len(p),3))
    a,b,e = d.a,d.b,d.e
    vals = {198:(a,b,e),199:(a*b,a*e,b*e),200:(a*a,b*b,e*e)}[n]
    v = pd.concat(vals,axis=1)
    for ticker,idx in p.groupby('ticker').indices.items():
        mask = d.ticker.eq(ticker)
        y = v[mask].rolling(22,1).mean().to_numpy()
        pos = d.loc[mask,'tp'].searchsorted(p.date.iloc[idx],side='left')
        x[idx] = np.vstack((np.zeros(3),y))[pos]
    return x


@lru_cache(None)
def history(period):
    return triples({h:source(period,h) for h in (1,5,22)})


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
    run(n,check,[f'P{k}' for k in K],calculate,'пересмотры на зрелых целях, идея после full и 2019')
