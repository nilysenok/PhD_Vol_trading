"""Разброс прогнозов без чтения оценочных метрик и файлов диагностики."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug150_152 import K,ENDS
from .krug159_161 import source
from .krug165_167 import slopes
from .state66 import KEY
from .g005_outputs import DATA,run


def stats(a):
    if a.shape[1]!=108 or not ((a>0)&np.isfinite(a)).all():
        raise ValueError('Неполная панель')
    mid = np.median(a.reshape(len(a),36,3),axis=2)
    return {183:np.quantile(a,[0,.5,1],axis=1).T,
            184:np.quantile(a,[.1,.5,.9],axis=1).T,
            185:np.quantile(mid,[0,.5,1],axis=1).T}


@lru_cache(None)
def pool(period,h):
    p = source(period,h)
    series = []
    for i in range(147,183):
        for tag in (('W50','W75','W100') if i<150 else ('P5','P22','P63')):
            name = f'H{i}_{tag}'
            d = pd.read_parquet(DATA/f'krug_{i}/{name}_{period}_h{h}.parquet',columns=KEY+[name])
            pd.testing.assert_frame_equal(p[KEY],d[KEY],check_exact=True)
            series.append(d[name].to_numpy())
    return stats(np.column_stack(series))


def warmup():
    for period in ENDS:
        for h in (1,5,22):
            pool(period,h)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    a = pool(period,h)
    f = p.H152_P22.to_numpy()[:,None]
    x = np.log(a[n]/f).clip(-2,2)
    bounds = np.log(a[183]/f)
    if (bounds[:,0]>0).any() or (bounds[:,2]<0).any():
        raise ValueError('База вне диапазона')
    result = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2)).clip(bounds[:,0],bounds[:,2])
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':p.H152_P22*np.exp(j)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'диапазон по бумаге, идея после full и 2019')
