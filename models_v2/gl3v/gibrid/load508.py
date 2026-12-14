"""Дробная память рынка и индивидуальной экспозиции."""
import pandas as pd
import numpy as np


def scale(y,m,w):
    r = y/m
    z = w*w/(w*w).sum()
    def e(v,s):
        return (v*s).sum(axis=1)
    common = e(m,w)*r.mean(axis=1)
    local = m.mean(axis=1)*e(r,w)
    linked = common*e(m*r,z)/(e(m,z)*e(r,z))
    return np.column_stack([common,local,linked])


def factors(p,a,w):
    raw = a.loc[a.date.ge('2014-01-01')].pivot(index='date',columns='ticker',values='rv')
    b = raw.where(raw.gt(0)&np.isfinite(raw)).dropna().sort_index()
    if b.shape[1]!=17:
        raise ValueError('Вселенная')
    out = np.zeros((len(p),3))
    pos = b.index.searchsorted(p.date,side='left')
    ok = pos>=252
    for t,idx in p.groupby('ticker').indices.items():
        ix = idx[ok[idx]]
        if not len(ix):
            continue
        take = pos[ix,None]-1-np.arange(252)
        m = np.median(b.drop(columns=t).to_numpy(),axis=1)
        out[ix] = scale(b[t].to_numpy()[take],m[take],w)
    return out,ok
