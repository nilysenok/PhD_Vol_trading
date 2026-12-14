"""Распределение индивидуальных отклонений от общей ошибки дня."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug159_161 import source,warmup as load_source,run,K,ENDS
from .krug165_167 import slopes
from .krug186_188 import apply


def shapes(q):
    u = q.assign(u=np.log(q.rv/q.H152_P22)).pivot(
        index='tp',columns='ticker',values='u').dropna().sort_index()
    if u.shape[1]!=17 or not q.tp.gt(q.date).all():
        raise ValueError('Вселенная или порядок')
    z = u.to_numpy()
    z = z-np.median(z,axis=1)[:,None]
    result = np.zeros((3,len(z)+1,17,3))
    for j in range(22,len(z)+1):
        a = z[max(0,j-63):j]
        x,l,m,h,y = np.quantile(a,[.1,.25,.5,.75,.9],axis=0)
        up = a>h+1.5*(h-l)
        dn = a<l-1.5*(h-l)
        result[0,j] = np.column_stack((h-l,y-x,y-h))
        result[1,j] = np.column_stack((h+l-2*m,y+x-2*m,(y-h)-(l-x)))
        result[2,j] = np.column_stack([mask.mean(axis=0) for mask in (up,dn,up|dn)])
    return u.index,u.columns,result-result.mean(axis=2,keepdims=True)


@lru_cache(None)
def panels(period):
    return shapes(source(period,1))


def warmup():
    load_source()
    for period in ENDS:
        panels(period)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    days,names,values = panels(period)
    if not p.ticker.isin(names).all():
        raise ValueError('Бумага')
    x = values[n-252,days.searchsorted(p.date,side='left'),names.get_indexer(p.ticker)]
    result = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':apply(p,j)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'форма распределения, идея после full и 2019')
