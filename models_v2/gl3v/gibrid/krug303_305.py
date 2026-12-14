"""Поправка по переходу из уже известного состояния h1."""
import numpy as np
import pandas as pd
from .krug150_152 import K,sums
from .krug159_161 import source,warmup,run
from .krug186_188 import apply


def transition(p,hist,lag):
    a = np.full(len(p),4)
    for ticker,idx in p.groupby('ticker').indices.items():
        past = hist[hist.ticker.eq(ticker)].sort_values('tp')
        loc = past.tp.searchsorted(p.date.iloc[idx],side='left')-lag
        valid = loc>=0
        a[idx[valid]] = past.state.to_numpy()[loc[valid]] & 3
    return 8*a+p.state.to_numpy()


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    s = transition(p,source(period,1),{303:1,304:5,305:22}[n])
    q = p.assign(Sgroup=s)
    terms = dict(v=(q.rv/q.H152_P22).clip(1/8,8)-1,count=1.)
    g,N = sums(q,terms,('Sgroup',))
    gi,Ni = sums(q,terms,('ticker','Sgroup'))
    d = g/(17+N)
    out = {}
    for k in K:
        u = (gi+k*d)/(k+Ni)
        b = np.log1p(u).clip(-np.log(2),np.log(2))
        out[f'P{k}'] = q.assign(deltaM=d,deltaI=u,B=b,**{f'H{n}_P{k}':apply(q,b)})
    return out


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'переходы состояний, идея после full и 2019')
