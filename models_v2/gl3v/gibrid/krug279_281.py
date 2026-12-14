"""Реакция на публикации о собраниях по доступной на дату истории."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug273_275 import source,regress,run,K,warmup as load_plans
from .meetings_daily import checked,YEARS


def classify(e):
    key = ['isin','ref']
    valid = e.code.isin(['MEET','XMET'])&e[['ticker','isin','ref']].notna().all(axis=1)
    a = e[valid].sort_values(['time','id']).drop_duplicates(key+['known'],keep='last').copy()
    a['known'] = pd.to_datetime(a.known)
    live = a.status.eq('plan')&pd.to_datetime(a.plan).ge(a.known)
    a['kind'] = np.where(a.status.eq('cancel'),281,0)
    a.loc[live,'kind'] = 279+a[live].duplicated(key).astype(int)
    return a[a.kind>0]


@lru_cache(None)
def events():
    return classify(pd.concat([checked(y) for y in YEARS],ignore_index=True))


def warmup():
    load_plans()
    events()


def news(p,e,n):
    x = np.zeros((len(p),3))
    for ticker,idx in p.groupby('ticker').indices.items():
        dates = e.loc[e.ticker.eq(ticker)&e.kind.eq(n),'known'].sort_values()
        counts = [dates.searchsorted(p.date.iloc[idx]-pd.Timedelta(days=k),side='right')
                  for k in (0,3,8,22)]
        x[idx] = np.log1p(-np.diff(np.column_stack(counts),axis=1))
    return x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,news(p,events(),n),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'обновления собраний, идея после full и 2019')
