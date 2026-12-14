"""Дневные состояния потока объявлений по времени публикации."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .disclosure_control import control
from .disclosure_match import ROOT,read,compare


def audit():
    for y in range(2014,2026):
        if control(y):
            raise ValueError(f'Пропуски в выдаче {y}')
    compare(2016,2021)
    for y in range(2022,2026):
        compare(y,y)


def prepare(raw):
    x = raw.copy()
    for col in ('time','known','record'):
        x[col] = pd.to_datetime(x[col],errors='raise')
    if not (x.time.dt.normalize()+pd.Timedelta(days=1)).equals(x.known):
        raise ValueError('Граница известности')
    if not x.cancel.isin(['True','False']).all() or x.ref.eq('').any():
        raise ValueError('Неполный статус или идентификатор')
    x['amount'] = pd.to_numeric(x.dps,errors='raise')
    x['amount'] *= np.where(x.ticker.eq('VTBR')&x.time.lt('2024-07-15'),5000.,1.)
    same = x.groupby(['isin','ref','time'])[['amount','currency','cancel','record']].nunique(dropna=False)
    if same.gt(1).any(axis=None):
        raise ValueError('Противоречие версий')
    x = x.sort_values(['time','id']).drop_duplicates(['isin','ref','known'],keep='last')
    ok = x.cancel.eq('False')&x.amount.gt(0)&x.currency.eq('RUB')&x.record.notna()
    x['cash'] = x.amount.where(ok,0.)
    return x


@lru_cache(None)
def source(end):
    year = min(2025,pd.Timestamp(end).year)
    raw = pd.concat([read(ROOT/f'DVCA_{y}.csv') for y in range(2016,year+1)],ignore_index=True)
    return prepare(raw.loc[raw.known.le(end)])


def active(x,dates):
    days = pd.DatetimeIndex(dates).unique().sort_values()
    rows = []
    for _,g in x.groupby(['isin','ref']):
        pos = g.known.searchsorted(days,side='right')-1
        chosen = g.iloc[pos[pos>=0]].copy()
        chosen['date'] = days[pos>=0]
        rows.append(chosen.loc[chosen.cash.gt(0)&chosen.record.ge(chosen.date)])
    if not rows:
        return x.iloc[:0].assign(date=pd.NaT)
    out = pd.concat(rows,ignore_index=True)
    if out.duplicated(['ticker','date','record','cash']).any():
        raise ValueError('Возможное повторное начисление')
    return out
