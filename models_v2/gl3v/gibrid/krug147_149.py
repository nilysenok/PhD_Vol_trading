"""Дивидендный календарь по датированным сообщениям."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .disclosure_state import source,active,audit
from .krug39_41_core import attach_prices,prices
from .krug81_83 import ENDS,FIXED
from .krug141_143 import reference,KEY
from .g005_outputs import run

WEIGHTS = (50,75,100)
COMBOS = ((False,False),(True,True),(False,True),(True,False))


def shift(dates,k,fixed):
    days = dates.to_numpy(dtype='datetime64[D]')
    years = range(dates.dt.year.min()-1,dates.dt.year.max()+2)
    closed = np.array([f'{y}-{m:02d}-{d:02d}' for y in years for m,d in FIXED if fixed],
                      dtype='datetime64[D]')
    return np.busday_offset(days,k,roll='backward',holidays=closed)


def additions(keys,e,quotes,h):
    if e.empty:
        return np.zeros((4,len(keys)))
    price = attach_prices(keys,quotes)
    idx = pd.MultiIndex.from_frame(keys)
    out = []
    for q,r in COMBOS:
        due = shift(e.record,np.where(e.date.lt('2023-07-31'),-1,0),r)
        projected = shift(e.date,h,q)
        d = e.loc[due==projected].groupby(KEY).cash.sum().reindex(idx,fill_value=0.).to_numpy()
        if ((d>0)&~price.price_date.lt(keys.date)).any():
            raise ValueError('Нарушена хронология цены')
        y = np.divide(d,price.close.to_numpy(),out=np.zeros(len(d)),where=d>0)
        if not (np.isfinite(y)&(y>=0)&(y<1)).all():
            raise ValueError('Проверить единицы DPS')
        out.append(y*y)
    return np.array(out)


@lru_cache(None)
def inputs(period,h):
    ref = reference(period,h)
    keys = ref[KEY]
    d = active(source(ENDS[period]),keys.date)
    return additions(keys,d,prices(),h)


def warmup():
    audit()
    for period in ENDS:
        for h in (1,5,22):
            inputs(period,h)


def calculate(base,period,h,n):
    x = reference(period,h)
    pd.testing.assert_frame_equal(x[base.columns],base,check_exact=True)
    a = inputs(period,h)
    j = a[n-147] if n<149 else a.mean(axis=0)
    p = base.assign(M=x.M,L=x.L,J=j)
    return {f'W{k}':p.assign(**{f'H{n}_W{k}':p.M*p.L+(k/100)*j}) for k in WEIGHTS}


def execute(n,check):
    run(n,check,[f'W{k}' for k in WEIGHTS],calculate,'уведомления DVCA, идея после full и 2019')
