"""Связь доходностей отдельных бумаг с рынком в пределах дня."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug111_113 import clean,DIR,XG,source as universe
from .krug159_161 import source,warmup as load_source,ENDS,run,K
from .krug273_275 import regress


@lru_cache(None)
def bars(end):
    data = {}
    for ticker in sorted(universe(end).ticker.unique()):
        path = DIR/f'{ticker}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        v = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))],
               columns=['timestamp','open','close','high','low'])
        data[ticker] = clean(v).r
    return pd.concat(data,axis=1).sort_index()


def market(r):
    count = r.notna().astype(int)
    others = count.rsub(count.sum(axis=1),axis=0)
    return r.fillna(0.).rsub(r.sum(axis=1),axis=0)/others.where(others>=12)


def daily(r,j):
    t = r.index+pd.Timedelta(minutes=j)
    m = market(r).reindex(t).set_axis(r.index)
    day = r.index.normalize()
    m.loc[t.normalize()!=day] = np.nan
    def totals(v):
        return v.groupby(day).sum(min_count=24)
    a = totals(r.pow(2).where(m.notna()))
    b = totals(m.pow(2).where(r.notna()))
    return totals(r*m)/np.sqrt((a*b).where((a*b)>0))


def signals(p,d):
    x = np.zeros((len(p),3))
    for ticker,ix in p.groupby('ticker').indices.items():
        v = d[ticker].dropna()
        pos = v.index.searchsorted(p.date.iloc[ix],side='left')
        for col,w in enumerate((1,5,22)):
            x[ix,col] = np.r_[0.,v.rolling(w).mean().fillna(0.)][pos]
    return x


@lru_cache(None)
def data(period,n):
    return daily(bars(ENDS[period]),10*(n-310))


def warmup():
    load_source()
    for end in ENDS.values():
        bars(end)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,signals(p,data(period,n)),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'опережение по свечам, идея после full и 2019')
