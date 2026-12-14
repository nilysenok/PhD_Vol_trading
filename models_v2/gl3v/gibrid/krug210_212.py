"""Устойчивость непрерывной и скачковой частей."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug150_152 import K,ENDS
from .krug159_161 import source
from .krug165_167 import slopes
from .krug186_188 import apply
from .state66 import source as raw,KEY
from .g005_outputs import run


def daily(frame):
    p = frame.loc[frame.rv>0].sort_values(KEY)
    jump = p.jump.fillna(0.).clip(lower=0,upper=p.rv)
    c = np.maximum(p.rv-jump,p.rv/20)
    g = c.groupby(p.date)
    m = g.transform('median').where(g.transform('count')>=12).dropna()
    c = c.loc[m.index]
    sub = p.loc[m.index,KEY].copy()
    j = p.rv.loc[m.index]-c

    def e(v,k):
        return v.groupby(sub.ticker).transform(lambda a:a.ewm(span=k,adjust=False).mean())

    u = c/m
    cols = [np.log(e(v,5)/e(v,63)) for v in (c,m,u)]
    cols.extend(np.log1p(e(j,k)/e(c,63)) for k in (5,22,63))
    cols.extend(np.log(e(u,k)/e(u,252)) for k in (5,22,63))
    for k,col in enumerate(cols):
        sub[f's{k}'] = col.clip(-2,2)
    return sub.sort_values('date')


def align(p,ind,n):
    keys = p[KEY].assign(pos=np.arange(len(p))).sort_values('date')
    cols = [f's{3*(n-210)+i}' for i in range(3)]
    a = pd.merge_asof(keys,ind[KEY+cols],on='date',by='ticker',allow_exact_matches=False,direction='backward')
    return a.sort_values('pos')[cols].fillna(0).to_numpy()


@lru_cache(None)
def indicators(period):
    return daily(raw(ENDS[period]))


def warmup():
    for period in ENDS:
        indicators(period)
        for h in (1,5,22):
            source(period,h)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = align(p,indicators(period),n)
    result = {}
    for k,b in slopes(p,x):
        a = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=a,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':apply(p,a)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'затухание скачков и уровня, идея после full и 2019')
