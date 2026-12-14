"""Динамика связи бумаги с рынком."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug150_152 import K,ENDS
from .krug159_161 import source
from .krug165_167 import slopes
from .state66 import source as raw,KEY
from .g005_outputs import run


def daily(frame):
    p = frame.sort_values(KEY)
    rv = p.rv.where(p.rv>0)
    ratio = rv/rv.groupby(p.ticker).transform(lambda a:a.shift().rolling(63,32).median())
    daily = ratio.groupby(p.date)
    md = daily.transform('median').where(daily.transform('count')>=12)
    sub = p.loc[ratio.notna()&md.notna(),KEY].copy()
    r = np.log(ratio.loc[sub.index]).clip(-2,2)
    m = np.log(md.loc[sub.index]).clip(-2,2)
    u = r-m
    up = u.groupby(sub.ticker).shift().fillna(0.)
    mp = m.groupby(sub.ticker).shift().fillna(0.)
    cols = (u*u,m*m,u*m,u*up,u*mp,m*up,u.clip(lower=0)**2,u.clip(upper=0)**2,
            r.clip(lower=0)*m.clip(lower=0))
    for j,col in enumerate(cols):
        sub[f's{j}'] = col.groupby(sub.ticker).transform(
            lambda z:z.rolling(22,1).mean()-z.rolling(252,1).mean())
    return sub.sort_values('date')


def align(p,ind,n):
    keys = p[KEY].assign(pos=np.arange(len(p))).sort_values('date')
    cols = [f's{3*(n-171)+i}' for i in range(3)]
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
                                   **{f'H{n}_P{k}':p.H152_P22*np.exp(a)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'динамика связи с рынком, идея после full и 2019')
