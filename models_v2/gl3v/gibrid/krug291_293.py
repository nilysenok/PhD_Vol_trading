"""Информация до даты первой доступной публикации."""
import numpy as np
import pandas as pd

from .krug279_281 import events,warmup,source,regress,run,K


def amplitudes(q,e,n):
    if not q.tp.gt(q.date).all():
        raise ValueError('Хронология')
    u = q.assign(u=np.log(q.rv/q.H152_P22).clip(-2,2)).pivot(
        index='tp',columns='ticker',values='u').dropna().sort_index()
    if u.shape[1]!=17 or not e.ticker.isin(u.columns).all():
        raise ValueError('Вселенная')
    m = u.rsub(u.sum(axis=1),axis=0)/16
    vol = q.assign(high=(q.state&2)>0).pivot(index='tp',columns='ticker',values='high').loc[u.index,u.columns]
    value = {291:u-m,292:m,293:vol}[n].rolling(5,1).mean().to_numpy()
    pos = u.index.searchsorted(e.known,side='left')
    col = u.columns.get_indexer(e.ticker)
    return e.assign(weight=np.vstack([np.zeros(17),value])[pos,col])


def inputs(p,q,e,n):
    z = amplitudes(q,e[e.kind.eq(279)],n)
    data = p[['ticker','date']].reset_index(drop=True).reset_index().merge(z[['ticker','known','weight']],on='ticker')
    age = (data.date-data.known).dt.days
    out = np.zeros((len(p),3))
    for j,(a,b) in enumerate(((0,2),(3,7),(8,21))):
        values = data[age.between(a,b)].groupby('index').weight.sum()
        out[values.index.to_numpy(dtype=int),j] = values
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,inputs(p,source(period,1),events(),n),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'до первого объявления, идея после full и 2019')
