"""Чувствительность к ошибке остальных инструментов на последних общих датах."""
import numpy as np
import pandas as pd

from .krug159_161 import source,warmup,run,K
from .krug165_167 import slopes
from .krug186_188 import apply


def factors(q,p,n):
    u = q.assign(u=np.log(q.rv/q.H152_P22).clip(-2,2)).pivot(
        index='tp',columns='ticker',values='u').dropna().sort_index()
    if u.shape[1]!=17 or not q.tp.gt(q.date).all() or not p.ticker.isin(u.columns).all():
        raise ValueError('Вселенная или порядок')
    m = u.rsub(u.sum(axis=1),axis=0)/16
    um = u*m
    mm = m*m
    beta = um.rolling(63,1).sum()/(5+mm.rolling(63,1).sum())
    pos = u.index.searchsorted(p.date,side='left')
    col = u.columns.get_indexer(p.ticker)
    def take(z):
        return np.vstack([np.zeros(17),z.to_numpy()])[pos,col]
    def factor(k):
        def avg(z):
            return z.rolling(k,1).mean()
        if n==240:
            return avg(u)-beta*avg(m)
        if n==241:
            return beta*avg(m)
        return avg(um)-beta*avg(mm)
    return take(beta),np.column_stack([take(factor(k)) for k in K])


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    beta,x = factors(source(period,1),p,n)
    result = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(beta=beta,B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':apply(p,j)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'ошибка остальных инструментов, идея после full и 2019')
