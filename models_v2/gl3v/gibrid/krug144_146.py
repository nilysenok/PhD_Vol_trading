"""Размер группы активных бумаг и историческая ошибка в состоянии."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug141_143 import warmup,reference,lookup,WINDOWS,KEY


def states(z):
    hit = z.ge(np.log(2))
    cnt = hit.groupby(level='date').transform('sum')
    return (hit*(1+cnt.gt(1).astype(int)+cnt.gt(5).astype(int))).astype(int)


@lru_cache(None)
def categories(period,n,k):
    return states(lookup(period,n-3,k))


def adjustment(p,state):
    if not p.tp.gt(p.date).all():
        raise ValueError('Хронология')
    e = (p.rv/(p.M*p.L+p.D)).clip(1/8,8)

    def totals(mask):
        hist = e.loc[mask].groupby(p.tp).agg(['sum','count']).sort_index().cumsum()
        idx = hist.index.searchsorted(p.date,side='left')
        return np.vstack([np.zeros(2),hist.to_numpy()])[idx].T
    s,c = totals(state.ge(0))
    g = (170+s)/(170+c)
    v = g.copy()
    for i in range(4):
        mask = state.eq(i)
        s,c = totals(mask)
        v[mask] = ((170*g+s)/(170+c))[mask]
    return g,v


def calculate(base,period,h,n):
    x = reference(period,h)
    pd.testing.assert_frame_equal(x[base.columns],base,check_exact=True)
    p = x[[*base.columns,'M','D','L']]
    idx = pd.MultiIndex.from_frame(p[KEY])
    out = {}
    for k in WINDOWS:
        st = categories(period,n,k).reindex(idx,fill_value=0).reset_index(drop=True)
        g,c = adjustment(p,st)
        out[f'N{k}'] = p.assign(state=st,G=g,C=c,**{f'H{n}_N{k}':p.M*p.L*np.sqrt(c/g)+p.D})
    return out


def execute(n,check):
    run(n,check,[f'N{k}' for k in WINDOWS],calculate,'ширина всплеска, идея после full и 2019')
