"""Индекс RVI до прогнозной даты из зафиксированной матрицы периода 2."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from .calendar72 import schedule,load_facts
from .g005_outputs import run
from .krug81_83 import ENDS,project
from .krug93_95 import pooled
from .state66 import PRICE,source,design,KEY

WINDOWS = (22,63,252)


@lru_cache(None)
def closes(period):
    raw = pd.read_parquet(PRICE,columns=['date','close_RVI'],
                          filters=[('date','<=',pd.Timestamp(ENDS[period]))])
    vals = raw.loc[raw.close_RVI.gt(0)&np.isfinite(raw.close_RVI)].drop_duplicates()
    if vals.date.duplicated().any() or vals.date.max()>pd.Timestamp(ENDS[period]):
        raise ValueError('Несогласованный индекс')
    return vals.set_index('date').close_RVI.sort_index()


def ratios(dates,index,k):
    med = index.shift(1).rolling(k).median()
    pos = index.index.searchsorted(dates,side='left')
    r = np.r_[np.nan,index/med][pos]
    last = pd.Series(pd.DatetimeIndex([pd.NaT]).append(index.index)[pos])
    if last.ge(dates).any():
        raise ValueError('Нарушена дата наблюдения')
    q = pd.Series(r).where((dates-last).dt.days.le(7))
    return q,last


def scale(p,raw):
    grid = pd.MultiIndex.from_product([raw.ticker.unique(),p.date.unique()],names=KEY).to_frame(index=False)
    a = design(raw,grid)
    by = a.set_index('date')[['d1','d5','d22']].replace([np.inf,-np.inf],np.nan).groupby(level=0)
    z = np.exp(by.median().mean(axis=1)).where(by.count().min(axis=1).ge(12))
    return p.date.map(z)


def calculate(base,period,h,n):
    p = pooled(period,h)
    pd.testing.assert_frame_equal(base,p[base.columns],check_exact=True)
    if n==100:
        cal = schedule(p[KEY],h,'PUBLIC',load_facts())
        active = project(p.date,h).U.gt(0)&p.date.dt.weekday.lt(5)&~cal.special
    if n==101:
        z = scale(p,source(ENDS[period]))
    out = {}
    for k in WINDOWS:
        q,last = ratios(p.date,closes(period),k)
        if n==99:
            m = np.sqrt(q)
        elif n==100:
            m = q.clip(lower=1).pow(2).where(active,1.)
        else:
            m = (q.pow(2)/z).pow(.25)
        part = p.assign(M=m.fillna(1.),rvi_date=last,q=q)
        part[f'H{n}_N{k}'] = part.P*part.M
        out[f'N{k}'] = part
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(99,100,101))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'N{k}' for k in WINDOWS],calculate,'прошлые цены RVI, идея после full и 2019')
