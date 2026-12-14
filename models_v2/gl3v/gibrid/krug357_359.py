"""Разложение связей оборота и волатильности на трёх последовательных лагах."""
from functools import lru_cache

import pandas as pd

from .krug159_161 import source,warmup,ENDS,K,run
from .krug273_275 import regress
from .krug342_344 import features
from .krug354_356 import history as cosines


def contrast(d):
    a,b,c = (d[k] for k in (354,355,356))
    return pd.DataFrame({357:(b-c)/2,358:(b+c)/2,359:a-(b+c)/2})


def deviations(d):
    q = contrast(d.dropna())
    return q-q.shift().rolling(63).mean()


@lru_cache(None)
def history(end,ticker):
    return deviations(cosines(end,ticker))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    table = pd.concat({t:history(ENDS[period],t)[n] for t in sorted(p.ticker.unique())},axis=1)
    q,x = features(p,h,table.sort_index())
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'направление связи оборота и дисперсии, после full и 2019')
