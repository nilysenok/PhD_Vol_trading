"""Seasonal intensity from completed calendar years of first disclosures."""
import sys
import subprocess
from functools import lru_cache
import numpy as np
import pandas as pd

from .krug279_281 import events,warmup as load
from .krug273_275 import projected,source,regress,run,K,ENDS
from .disclosure_state import audit,source as dividends


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_notice447.py'],check=True)


def warmup():
    load()
    audit()


def first(d):
    return d.sort_values(['time','id']).drop_duplicates(['isin','ref'],keep='first')


@lru_cache(None)
def streams(period):
    m = events()
    return [(m.loc[m.kind.eq(279)&m.code.eq(c)],2015) for c in ('MEET','XMET')]+[
        (first(dividends(ENDS[period])),2017)]


def phase(d):
    month = np.array([0,31,60,91,121,152,182,213,244,274,305,335])
    return month[d.dt.month.to_numpy()-1]+d.dt.day.to_numpy()-1


def channel(p,e,start,n):
    x = np.zeros(len(p))
    pf = phase(p.PF)
    for yr,idx in p.groupby(p.date.dt.year).indices.items():
        stop = min(yr,2026)
        count = stop-start
        if count<=0:
            continue
        prev = e.loc[e.known.dt.year.between(start,stop-1)]
        if len(prev)==0:
            continue
        if prev.known.max()>=p.date.iloc[idx].min():
            raise ValueError('История содержит будущие даты')
        diff = abs(np.arange(366)[:,None]-phase(prev.known))
        weights = (7-np.minimum(diff,366-diff)).clip(min=0)
        market = weights.sum(1)/(7*17*count)
        for t,loc in p.iloc[idx].groupby('ticker').indices.items():
            pos = idx[loc]
            own = weights[:,prev.ticker.eq(t).to_numpy()].sum(1)/7
            if n==447:
                s = market
            elif n==448:
                s = own/count
            elif n==449:
                s = (own+market)/(count+1)
            else:
                raise ValueError(n)
            x[pos] = s[pf[pos]]
    return x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    keys = projected(period,h)
    x = np.column_stack([channel(keys,e,start,n) for e,start in streams(period)])
    return regress(p,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'сезонность первых раскрытий после full и 2019')
