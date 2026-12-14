"""Поправка по завершённым отклонениям от графика будней."""
import numpy as np
import pandas as pd

from .krug261_263 import source,warmup,calendar,run,K
from .krug147_149 import shift


def counts(p,h):
    if not p.tp.gt(p.date).all() or p.duplicated(['ticker','tp']).any():
        raise ValueError('Хронология')
    delta = (p.tp-pd.to_datetime(shift(p.date,h,False))).dt.days
    x = np.zeros((len(p),3))
    for idx in p.groupby('ticker').indices.values():
        u = idx[np.argsort(p.tp.to_numpy()[idx])]
        z = delta.iloc[u]
        past = np.column_stack((z.lt(0).rolling(63,1).sum(),z.gt(0).rolling(63,1).sum(),
                                np.minimum(np.arange(1,len(z)+1),63)))
        pos = p.tp.iloc[u].searchsorted(p.date.iloc[idx],side='left')
        x[idx] = np.vstack([np.zeros(3),past])[pos]
    return x.T


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    minus,plus = calendar(period,h)
    a,b,c = counts(p,h)
    out = {}
    risk = p.M*((1-p.w)*p.L+p.w*p.f_harj)
    for k in K:
        l,r = a/(c+k),b/(c+k)
        d = {267:(1-l)*p.D+l*minus,268:(1-r)*p.D+r*plus,
             269:(1-l-r)*p.D+l*minus+r*plus}[n]
        out[f'P{k}'] = p.assign(leftW=l,rightW=r,Dnew=d,**{f'H{n}_P{k}':p.C*(risk+d)})
    return out


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'сдвиг сессий, идея после full и 2019')
