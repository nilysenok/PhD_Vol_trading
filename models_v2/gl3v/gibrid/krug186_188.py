"""Индивидуальные реакции на ранние прогнозы по свечам."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug150_152 import K,ENDS
from .krug159_161 import source
from .krug165_167 import slopes
from .state66 import KEY
from .g005_outputs import DATA,run


def ratios(s,l):
    v = np.where(np.isnan(s),l,s)
    if not ((v>0)&np.isfinite(v)).all():
        raise ValueError('Некорректный ранний прогноз')
    return np.log(v/l).clip(-2,2)


@lru_cache(None)
def indicators(period,h):
    p = source(period,h)
    series = []
    for i in range(126,132):
        d = pd.read_parquet(DATA/f'krug_{i}/H{i}_V_{period}_h{h}.parquet',columns=KEY+['S'])
        pd.testing.assert_frame_equal(p[KEY],d[KEY],check_exact=True)
        series.append(ratios(d.S.to_numpy(),p.L.to_numpy()))
    a = np.column_stack(series)
    return {186:a[:,:3],187:a[:,3:],188:a[:,:3]-a[:,3:]}


def warmup():
    for period in ENDS:
        for h in (1,5,22):
            indicators(period,h)


def apply(p,j):
    return p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(j)+p.D)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = indicators(period,h)[n]
    result = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':apply(p,j)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'перенос после ранней валидации, идея после full и 2019')
