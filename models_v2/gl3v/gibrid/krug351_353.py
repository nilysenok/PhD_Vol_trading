"""Надёжность измерения и форма переноса прошлой волатильности."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug111_113 import clean,DIR,XG
from .krug159_161 import source,warmup,ENDS,K,run
from .krug273_275 import regress


def measures(bars):
    raw = clean(bars)
    grid = pd.Index(np.arange(600,1101,10))
    minute = (raw.index-raw.index.normalize()).total_seconds()/60
    if not minute.isin(grid).all():
        raise ValueError('Свеча вне сетки')
    p = raw.assign(day=raw.index.normalize(),minute=minute)
    m = p.pivot(index='day',columns='minute',values=['r','sq'])
    r = m['r'].reindex(columns=grid).dropna()
    s = (r**2).sum(axis=1)
    s = s[s>0]
    r = r.loc[s.index]
    pairs = r.to_numpy()[:,1:]+r.to_numpy()[:,:-1]
    return pd.DataFrame({'s':s,351:np.sqrt((r**4).sum(axis=1))/s,
        352:(pairs**2).sum(axis=1)/(2*s),
        353:np.log1p(m['sq'].loc[s.index,grid].sum(axis=1)/s)})


@lru_cache(None)
def history(end,ticker):
    path = DIR/f'{ticker}.parquet'
    if not path.resolve().is_relative_to(XG.resolve()):
        raise ValueError(path)
    bars = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))],
               columns=['timestamp','open','close','high','low'])
    q = measures(bars)
    med = q.shift().rolling(63).median()
    level = np.log(q.s/med.s).clip(-2,2)
    return (q-med).drop(columns='s').clip(-2,2).mul(level,axis=0).dropna()


def features(p,series):
    dates = np.full(len(p),np.datetime64('NaT','ns'))
    x = np.zeros((len(p),3))
    for ticker,ix in p.groupby('ticker').indices.items():
        a = series[ticker]
        pos = a.index.searchsorted(p.date.iloc[ix],side='left')
        keep = pos>0
        dates[ix[keep]] = a.index.to_numpy()[pos[keep]-1]
        fresh = dates[ix]>=p.date.to_numpy()[ix]-np.timedelta64(7,'D')
        for i,(lo,hi) in enumerate(((1,1),(2,5),(6,22))):
            ok = (pos>=hi)&fresh
            x[ix[ok],i] = a.to_numpy()[pos[ok,None]-np.arange(lo,hi+1)].mean(axis=1)
    if (dates>=p.date.to_numpy()).any() or not np.isfinite(x).all():
        raise ValueError('Дата или значение')
    return p.assign(source_date=dates),x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,{t:history(ENDS[period],t)[n] for t in p.ticker.unique()})
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'надёжность дневного измерения, после full и 2019')
