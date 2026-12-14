"""Состояние до открытия сессии, К69–71."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug39_41_core import PRICE

KEY = ['ticker', 'date']
NUM = ['rv','rv_morning','rv_midday','rv_evening','rsv_neg','jump']
BASE = ['d1','d5','d22','logB']
FEATURES = {
    66: {'A':['am','pm'], 'B':['diff','abs_diff'], 'C':['am','pm','mid','concentration']},
    67: {'A':['down','jump_share'], 'B':['down_jump','up_jump'],
         'C':['down','jump_share','down_jump','up_jump']},
    68: {'A':['m','q'], 'B':['breadth','bm'], 'C':['m','q','breadth','interaction']},
}


@lru_cache(None)
def source(end):
    p = pd.read_parquet(PRICE, columns=KEY+NUM,
                        filters=[('date','<=',pd.Timestamp(end))])
    if p.duplicated(KEY).any() or p.date.max() > pd.Timestamp(end) or p.ticker.nunique()!=17:
        raise ValueError('Нарушена граница входа или состав бумаг')
    return p.sort_values(KEY).reset_index(drop=True)


def state(raw):
    # Каждая строка описывает состояние на закрытии этой сессии.
    s = raw.copy()
    by = s.groupby('ticker').rv
    s['B'] = by.transform(lambda x:x.where(x.gt(0)).rolling(63,min_periods=32).median())
    s['logB'] = np.log(s.B.clip(lower=1e-12))
    for k in (1,5,22):
        mean = by.transform(lambda x:x.rolling(k).mean())
        s[f'd{k}'] = np.log((mean/s.B).clip(lower=1e-12))
    for c, name in zip(NUM[1:], ['am','mid','pm','down','jump_share']):
        s[name] = (s[c]/s.rv.clip(lower=1e-12)).fillna(0)
    s['diff'] = s.am-s.pm
    s['abs_diff'] = s['diff'].abs()
    s['concentration'] = s.am**2+s.mid**2+s.pm**2
    s['down_jump'] = s.down*s.jump_share
    s['up_jump'] = (1-s.down)*s.jump_share
    return s.drop(columns=NUM).rename(columns={'date':'observed'})


def design(raw, keys):
    if keys.duplicated(KEY).any():
        raise ValueError('Повторы текущих ключей')
    hist = state(raw.sort_values(KEY)).sort_values('observed')
    grid = pd.MultiIndex.from_product([raw.ticker.unique(), keys.date.unique()],
                                      names=KEY).to_frame(index=False).sort_values('date')
    x = pd.merge_asof(grid,hist,by='ticker',left_on='date',right_on='observed',
                      direction='backward',allow_exact_matches=False)
    if x.observed.ge(x.date).any():
        raise ValueError('Использовано закрытие текущей или будущей сессии')
    grouped = x.groupby('date').d1
    enough = grouped.transform('count').ge(12)
    x['m'] = grouped.transform('median').where(enough,0.)
    x['q'] = (grouped.transform('quantile',.75) - grouped.transform('quantile',.25)).where(enough,0.)
    x['breadth'] = x.d1.gt(0).where(x.d1.notna()).astype(float).groupby(x.date).transform('mean').where(enough,0.)
    x['bm'] = x.breadth*x.m
    x['interaction'] = x.m*x.d1
    return keys[KEY].merge(x,on=KEY,how='left',validate='one_to_one')


def training(end,h):
    raw = source(end)
    x = design(raw,raw[KEY])
    targets = raw.groupby('ticker')[['date','rv']].shift(-h)
    x['tp'] = targets.date
    x['y'] = targets.rv
    good = x.y.gt(0) & np.isfinite(x.y) & np.isfinite(x[BASE]).all(axis=1)
    return x.loc[good & x.tp.le(pd.Timestamp(end))].copy()
