"""Поправки на долю, ранг и отношение к остальным инструментам."""
import numpy as np
import pandas as pd

from .krug159_161 import source,warmup,run,K
from .krug186_188 import apply


def relative(p,n,queries=None):
    u = p.assign(u=p.rv/p.H152_P22).pivot(index='tp',columns='ticker',values='u').dropna().sort_index()
    if u.shape[1]!=17 or not p.tp.gt(p.date).all():
        raise ValueError('Вселенная или порядок дат')
    if n==222:
        r = 17*u.to_numpy()/u.sum(axis=1).to_numpy()[:,None]
    elif n==223:
        r = u.rank(axis=1).to_numpy()/9
    else:
        a = u.to_numpy()
        others = np.column_stack([np.median(np.delete(a,i,axis=1),axis=1) for i in range(17)])
        r = a/others
    if queries is not None:
        p = queries
        if not p.ticker.isin(u.columns).all():
            raise ValueError('Нет истории бумаги')
    pos = u.index.searchsorted(p.date,side='left')
    col = u.columns.get_indexer(p.ticker)
    s = np.vstack([np.zeros(17),np.cumsum(r.clip(.25,4.),axis=0)])
    for m in K:
        j = np.maximum(0,pos-m)
        v = (22+s[pos]-s[j])/(22+pos-j)[:,None]
        log = np.log(v)
        yield m,pos-j,v[np.arange(len(p)),col],log[np.arange(len(p)),col]-log.mean(axis=1)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return {f'P{m}':p.assign(N=N,Vrel=v,B=b,**{f'H{n}_P{m}':apply(p,b)})
            for m,N,v,b in relative(p,n)}


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'относительная ошибка бумаги, идея после full и 2019')
