"""Поправка на плотность публикаций других эмитентов."""
import numpy as np
import pandas as pd

from .krug279_281 import events,warmup,source,regress,run,K


def density(p,e,n):
    if p.ticker.nunique()!=17 or not e.ticker.isin(p.ticker).all():
        raise ValueError('Вселенная')
    if n!=290:
        e = e[e.kind.eq(n-9)]
    days = pd.DatetimeIndex(p.date.unique()).sort_values()
    tickers = pd.Index(sorted(p.ticker.unique()))
    flags = np.zeros((len(days),17,3))
    for ticker,block in e.groupby('ticker'):
        dates = block.known.sort_values()
        counts = [dates.searchsorted(days-pd.Timedelta(days=k),side='right') for k in (0,3,8,22)]
        flags[:,tickers.get_loc(ticker)] = np.diff(np.column_stack(counts),axis=1)<0
    idx = days.get_indexer(p.date)
    own = flags[idx,tickers.get_indexer(p.ticker)]
    peer = (flags.sum(axis=1)[idx]-own)/16
    return {288:own*(1-peer),289:own*peer,290:peer}[n]


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,density(p,events(),n),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'частота публикаций, идея после full и 2019')
