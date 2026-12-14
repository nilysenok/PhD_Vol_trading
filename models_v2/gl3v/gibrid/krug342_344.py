"""Моменты времени накопления внутридневной дисперсии."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug111_113 import clean,DIR,XG
from .krug159_161 import source,warmup,ENDS,K,run
from .krug273_275 import regress


def shape(bars):
    raw = clean(bars).r
    grid = pd.Index(np.arange(600,1101,10))
    minute = (raw.index-raw.index.normalize()).total_seconds()/60
    if not minute.isin(grid).all():
        raise ValueError('Свеча вне сетки')
    s = (raw**2).to_frame('s').assign(date=raw.index.normalize(),minute=minute)
    s = s.pivot(index='date',columns='minute',values='s').reindex(columns=grid).dropna()
    p = s.div(s.sum(axis=1),axis=0).dropna()
    t = np.arange(51)/50
    m = (p*t).sum(axis=1)
    width = np.sqrt((p*(t[None,:]-m.to_numpy()[:,None])**2).sum(axis=1))
    return pd.DataFrame({342:m,343:width,344:p.max(axis=1)})


@lru_cache(None)
def history(end,ticker):
    path = DIR/f'{ticker}.parquet'
    if not path.resolve().is_relative_to(XG.resolve()):
        raise ValueError(path)
    bars = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))],
               columns=['timestamp','open','close','high','low'])
    a = shape(bars)
    return a-a.shift().rolling(63).median()


def features(p,h,table):
    common = table.median(axis=1).where(table.count(axis=1)>=12)
    dates = np.full(len(p),np.datetime64('NaT','ns'))
    x = np.zeros((len(p),3))
    for ticker,ix in p.groupby('ticker').indices.items():
        local = table[ticker]-common
        daily = pd.DataFrame(dict(m=common,l=local,j=common*local)).dropna()
        pos = daily.index.searchsorted(p.date.iloc[ix],side='left')
        keep = pos>0
        dates[ix[keep]] = daily.index.to_numpy()[pos[keep]-1]
        ok = (pos>=h)&(dates[ix]>=p.date.to_numpy()[ix]-np.timedelta64(7,'D'))
        x[ix[ok]] = daily.rolling(h).mean().to_numpy()[pos[ok]-1]
    if (dates>=p.date.to_numpy()).any() or not np.isfinite(x).all():
        raise ValueError('Дата или значение')
    return p.assign(source_date=dates),x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    table = pd.concat({t:history(ENDS[period],t)[n] for t in sorted(p.ticker.unique())},axis=1)
    q,x = features(p,h,table.sort_index())
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'форма внутридневного риска, после full и 2019')
