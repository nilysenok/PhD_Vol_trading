"""Даты и локальные избытки условного среднего К506."""
import numpy as np
import pandas as pd
from .krug150_152 import sums, K


def triggers(p,data):
    if data.ticker.nunique()!=17 or data.duplicated(['date','ticker']).any():
        raise ValueError('Вселенная')
    cols = ['rv','jump','rv_evening','rsv_neg']
    valid = np.isfinite(data[cols]).all(axis=1)&data.rv.gt(0)
    d = data.loc[valid].pivot(index='date',columns='ticker',values=cols).dropna().sort_index()
    k = d.rv.columns.get_indexer(p.ticker)
    pos = d.index.searchsorted(p.date,side='left')-1
    if (k<0).any():
        raise ValueError('Бумага')
    if len(d)<2:
        return np.zeros((len(p),3),dtype=float)
    j,e,b = [(d[c]>=d.rv/2).to_numpy() for c in cols[1:]]
    def flag(active,peers,n):
        other = peers.sum(axis=1)[:,None]-peers.astype(int)
        return (~active&(other>=n))[pos,k]&(pos>=1)
    return np.column_stack([flag(j,j&~np.roll(j,1,axis=0),1),flag(e,e,9),
                            flag(b,b&np.roll(b,1,axis=0),9)]).astype(float)


def predict(p,x):
    out = {}
    terms = dict(y=p.rv/p.H152_P22-1,n=1.)
    for i,k in enumerate(K):
        use = x[:,i].astype(bool)
        t,n = sums(p,terms,mask=use)
        a,b = sums(p,terms,('ticker',),use)
        u = np.maximum(0,(a+17*t/(n+17))/(b+17))
        d = x[:,i]*u
        out[f'P{k}'] = p.assign(**{f'x{j+1}':x[:,j] for j in range(3)},
                       **{f'b{j+1}':u if j==i else 0. for j in range(3)},
                       B=np.log1p(d),**{f'H503_P{k}':p.H152_P22*(1+d)})
    return out
