"""Дефицит оборота и возврат в диапазон. К508."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug111_113 import clean,DIR,XG
from .state66 import source
from .krug159_161 import ENDS


def daily(frame):
    d = clean(frame).sort_index()
    a = frame.set_index('timestamp').loc[d.index]
    h = np.log(a.high/a.low)
    u = a.volume*a.close
    if not (np.isfinite(u)&(u>=0)).all():
        raise ValueError('Оборот')
    day = u.index.normalize()
    def fraction(x):
        total = x.groupby(day).transform('sum',min_count=24)
        return x/total.where(total.gt(0))
    q,v = fraction(h*h),fraction(u)
    ratio = (d.r.abs()/h.where(h>0)).fillna(0.).clip(upper=1)
    adjacent = u.index.to_series().diff().eq(pd.Timedelta(minutes=10))
    thin = adjacent&v.lt(v.shift())&q.gt(q.shift())
    signals = pd.DataFrame(dict(retrace=np.minimum(q,v)*(1-ratio),
                 price=(q-v).clip(lower=0)*ratio,exit=np.minimum(v.shift(),q).where(thin,0.)))
    y = signals.groupby(day).sum(min_count=24).dropna()
    return (y-y.shift().rolling(22).median()).clip(lower=0).fillna(0.)


@lru_cache(None)
def history(period):
    end = pd.Timestamp(ENDS[period])
    if end>pd.Timestamp('2026-02-03'):
        raise ValueError('Граница')
    result = {}
    for ticker in sorted(source(ENDS[period]).ticker.unique()):
        path = DIR/f'{ticker}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        bars = pd.read_parquet(path,columns=['timestamp','open','close','high','low','volume'],
                filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
                         ('timestamp','<',end+pd.Timedelta(days=1))])
        result[ticker] = daily(bars)
    return result


def signals(p,days):
    out = np.zeros((len(p),3))
    for ticker,ix in p.groupby('ticker').indices.items():
        a = days[ticker]
        pos = a.index.searchsorted(p.date.iloc[ix],side='left')
        out[ix] = np.vstack([np.zeros((1,3)),a.to_numpy()])[pos]
    return out
