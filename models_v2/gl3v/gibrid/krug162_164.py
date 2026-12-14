"""Частота, сила и повторяемость специфических движений."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug150_152 import K,ENDS
from .krug156_158 import effects
from .krug159_161 import source
from .state66 import source as raw,KEY


def daily(frame):
    p = frame.sort_values(KEY)
    rv = p.rv.where(p.rv>0)
    denom = rv.groupby(p.ticker).transform(lambda a:a.shift().rolling(63,32).median())
    relative = rv/denom
    market = relative.groupby(p.date)
    s = (relative/market.transform('median')).where(market.transform('count')>=12).dropna()
    group = p.ticker.loc[s.index]
    j = (s>=4).astype(float)
    repeat = j*j.groupby(group).transform(lambda a:a.shift().rolling(5,1).max().fillna(0))
    def diff(a,k):
        return a.groupby(group).transform(lambda v:v.rolling(k,1).mean()-v.rolling(252,1).mean())
    return p.loc[s.index,KEY].assign(freq=5*diff(j,22),
            strength=diff(np.log(s.clip(1,8)),22),repeat=10*diff(repeat,63)).sort_values('date')


def align(p,ind):
    keys = p[KEY].assign(pos=np.arange(len(p))).sort_values('date')
    a = pd.merge_asof(keys,ind,on='date',by='ticker',allow_exact_matches=False,direction='backward')
    return a.sort_values('pos')[['freq','strength','repeat']].fillna(0).to_numpy()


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
    x = align(p,indicators(period))[:,n-162]
    b = effects(p.assign(z=x),156)
    return {f'P{k}':p.assign(x=x,B=b[k],**{f'H{n}_P{k}':p.H152_P22*np.exp(b[k])}) for k in K}


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'скачки относительно рынка, идея после full и 2019')
