"""Перенос созревших ошибок h1 между бумагами."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .g005_outputs import DATA,run
from .krug150_152 import K,ENDS


@lru_cache(None)
def source(period,h):
    return pd.read_parquet(DATA/f'krug_152/H152_P22_{period}_h{h}.parquet')


def warmup():
    for period in ENDS:
        for h in (1,5,22):
            source(period,h)


def features(p,hist,n):
    if not hist.tp.gt(hist.date).all():
        raise ValueError('Хронология h1')
    v = np.log(hist.rv/hist.H152_P22).clip(-2,2)
    a = hist.assign(e=v).pivot(index='tp',columns='ticker',values='e').sort_index(axis=1)
    if a.shape[1]<17:
        return np.zeros((len(p),17))
    if a.shape[1]!=17 or not p.ticker.isin(a.columns).all():
        raise ValueError('Состав')
    a = a.dropna().sort_index().rolling(5,min_periods=1).mean()
    pos = a.index.searchsorted(p.date,side='left')
    x = np.vstack((np.zeros(17),a.to_numpy()))[pos]
    if n==160:
        return x-x.mean(axis=1,keepdims=True)
    x[np.arange(len(p)),a.columns.get_indexer(p.ticker)] = 0
    return np.maximum(x,0) if n==161 else x


def ridge(p,x):
    if not p.tp.gt(p.date).all():
        raise ValueError('Хронология')
    out = {k:np.zeros(len(p)) for k in K}
    y = (p.rv/p.H152_P22).clip(1/8,8).to_numpy()-1
    dim = x.shape[1]
    eye = np.eye(dim)
    for idx in p.groupby('ticker').indices.values():
        u = idx[np.argsort(p.tp.to_numpy()[idx])]
        m = np.searchsorted(p.tp.to_numpy()[u],p.date.to_numpy()[idx])
        z = x[u]
        g = np.vstack((np.zeros(dim),(z*y[u,None]).cumsum(0)))[m]
        v = np.concatenate((np.zeros((1,dim,dim)),(z[:,None,:]*z[:,:,None]).cumsum(0)))[m]
        for k in K:
            b = np.linalg.solve(v+k*eye,g[:,:,None])[:,:,0]
            out[k][idx] = np.einsum('ij,ij->i',x[idx],b)
    return {k:b.clip(-np.log(2),np.log(2)) for k,b in out.items()}


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = features(p,source(period,1),n)
    return {f'P{k}':p.assign(B=b,**{f'H{n}_P{k}':p.H152_P22*np.exp(b)})
            for k,b in ridge(p,x).items()}


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'перенос между бумагами, идея после full и 2019')
