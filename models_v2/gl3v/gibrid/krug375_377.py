"""Продолжение или разворот движения на трёх масштабах."""
from functools import lru_cache
import sys
import subprocess

import numpy as np
import pandas as pd

from .krug309_311 import bars,market,source,ENDS,K,run,regress,load_source as warmup


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_blocks375.py'],check=True)


def blocks(r):
    days = r.index.normalize()
    minutes = (r.index-days).total_seconds()/60
    grid = np.arange(600,1101,10)
    if not minutes.isin(grid).all():
        raise ValueError('Свеча вне сетки')
    a = r.where(np.isfinite(r)).to_frame('x').assign(day=days,m=minutes)
    a = a.pivot(index='day',columns='m',values='x').reindex(columns=grid).dropna()
    v = a.to_numpy()
    cols = {}
    for b in (1,4,16):
        z = np.lib.stride_tricks.sliding_window_view(v,b,axis=1).sum(axis=-1)
        u,w = z[:,:-b],z[:,b:]
        den = (u*u+w*w).sum(axis=1)
        cols[b] = 2*(u*w).sum(axis=1)/np.where(den>0,den,1.)
    return pd.DataFrame(cols,index=a.index)


@lru_cache(None)
def history(end,n):
    r = bars(end)
    if n==376:
        r = market(r)
    if n==377:
        r = r-market(r)
    return {t:blocks(r[t]) for t in r}


def features(p,h,table):
    dates = np.full(len(p),np.datetime64('NaT','ns'))
    x = np.zeros((len(p),3))
    for ticker,ix in p.groupby('ticker').indices.items():
        daily = table[ticker]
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
    q,x = features(p,h,history(ENDS[period],n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'разворот между блоками после full и 2019')
