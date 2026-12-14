"""Опережение и запаздывание оборота относительно дисперсии внутри дня."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug111_113 import clean,DIR,XG
from .krug159_161 import source,warmup,ENDS,K,run
from .krug273_275 import regress
from .krug342_344 import features


def alignment(x,y):
    norm = np.sqrt((x*x).sum(axis=1)*(y*y).sum(axis=1))
    return np.divide((x*y).sum(axis=1),norm,out=np.full(len(x),np.nan),where=norm>0)


def lead(p,v):
    return {354:alignment(p,v),355:alignment(p[:,1:],v[:,:-1]),
            356:alignment(p[:,:-1],v[:,1:])}


def daily(bars):
    raw = clean(bars)
    a = bars.set_index('timestamp').loc[raw.index]
    if not (a.volume.ge(0)&np.isfinite(a.volume)).all():
        raise ValueError('Некорректный объём')
    grid = pd.Index(np.arange(600,1101,10))
    minute = (raw.index-raw.index.normalize()).total_seconds()/60
    if not minute.isin(grid).all():
        raise ValueError('Свеча вне сетки')
    t = raw.assign(day=raw.index.normalize(),minute=minute,
                   turnover=a.volume*a.close,energy=raw.r**2)
    def wide(key):
        return t.pivot(index='day',columns='minute',values=key).reindex(columns=grid).dropna()
    p,v = wide('energy'),wide('turnover')
    if not p.index.equals(v.index):
        raise ValueError('Разные дни')
    keep = (p.sum(axis=1)>0)&(v.sum(axis=1)>0)
    def residual(m):
        z = m.loc[keep]
        q = z.div(z.sum(axis=1),axis=0)
        return (q-q.shift().rolling(63).mean()).to_numpy()
    return pd.DataFrame(lead(residual(p),residual(v)),index=p.index[keep])


@lru_cache(None)
def history(end,ticker):
    path = DIR/f'{ticker}.parquet'
    if not path.resolve().is_relative_to(XG.resolve()):
        raise ValueError(path)
    bars = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))],
               columns=['timestamp','open','close','high','low','volume'])
    return daily(bars)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    table = pd.concat({t:history(ENDS[period],t)[n] for t in sorted(p.ticker.unique())},axis=1)
    q,x = features(p,h,table.sort_index())
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'время активности и дисперсии, после full и 2019')
