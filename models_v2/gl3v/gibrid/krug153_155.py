"""Индивидуальные ошибки с затуханием и исключением общего движения."""
import numpy as np
import pandas as pd

from .krug150_152 import inputs,warmup,estimates,K
from .g005_outputs import run


def innovations(p,relative):
    if p.duplicated(['ticker','tp']).any() or not p.tp.gt(p.date).all():
        raise ValueError('Ключ истории')
    x = (p.rv/(p.M*p.L+p.D)).clip(1/8,8)
    if not relative:
        return x
    a = p.assign(x=x).pivot(index='tp',columns='ticker',values='x')
    med = pd.DataFrame({j:a.drop(columns=j).median(axis=1) for j in a})
    med = med.where(a.count(axis=1)>=13,axis=0)
    return x/med.to_numpy()[a.index.get_indexer(p.tp),a.columns.get_indexer(p.ticker)]


def factors(query,hist,n):
    x = innovations(hist,n==155)
    days = 63 if n==153 else 22
    ref = pd.Timestamp('2014-01-01')
    out = {k:np.ones(len(query)) for k in K}
    for ticker,idx in query.groupby('ticker').indices.items():
        s = x.loc[hist.ticker.eq(ticker)].dropna()
        dates = pd.DatetimeIndex(hist.tp.loc[s.index])
        order = dates.argsort()
        t = pd.DatetimeIndex(query.date.iloc[idx])
        m = dates[order].searchsorted(t,side='left')
        z = s.to_numpy()[order]
        q = np.exp2((dates[order]-ref).days.to_numpy()/days)
        v = np.exp2((ref-t).days.to_numpy()/days)
        def total(a):
            return np.r_[0.,np.cumsum(a)][m]
        for k in K:
            out[k][idx] = ((k+total(q*z)*v)/(k+total(q)*v))/((k+total(z))/(k+m))
    return out


def calculate(base,period,h,n):
    p = inputs(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    u = factors(p,p if n==153 else inputs(period,1),n)
    result = {}
    for key,d in estimates(p,152):
        f = d.pop(f'H152_{key}')
        a = u[int(key[1:])]
        result[key] = d.assign(U=a,**{f'H{n}_{key}':f*np.sqrt(a)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'затухание и перенос ошибок по бумаге, идея после full и 2019')
