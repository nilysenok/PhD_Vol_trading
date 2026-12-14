"""Индекс в течение дня по завершённым барам."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from . import puti
from .g005_outputs import run
from .krug66_68 import DATA
from .krug81_83 import ENDS

XG = puti.UP/'PhD_Vol_trading_gl3v_xgb'
BARS = XG/'moex_discovery/data/dataset_final/02_external/candles_10m/RVI.parquet'
WINDOWS = (5,22,63)


def daily(raw):
    x = raw.copy()
    for col in ('begin','end'):
        x[col] = pd.to_datetime(x[col])
    day = x.begin.dt.normalize()
    if x.end.lt(x.begin).any() or x.begin.duplicated().any() or not day.equals(x.end.dt.normalize()):
        raise ValueError('Некорректная шкала баров')
    valid = (x.begin>=day+pd.Timedelta(hours=10))&(x.end<day+pd.Timedelta(hours=18,minutes=30))
    x = x.loc[valid&x.close.gt(0)&np.isfinite(x.close)].sort_values('begin')
    x['date'] = x.begin.dt.normalize()
    g = x.groupby('date')
    days = g.agg(r=('close','last'),v=('close','median'),n=('close','size'),observed=('end','max'))
    days['e'] = g.head(5).groupby('date').close.median()
    return days.loc[days.n.ge(10)]


@lru_cache(None)
def history(period):
    if not BARS.resolve().is_relative_to(XG.resolve()):
        raise ValueError('Заменён архив')
    raw = pd.read_parquet(BARS,columns=['begin','end','close'],
                          filters=[('begin','>=','2014-01-01'),('begin','<=',ENDS[period]+' 23:59:59')])
    return daily(raw)


def multipliers(hist,n):
    z = {108:hist.r,109:hist.r/hist.e,110:hist.r/hist.v}[n]
    ok = hist.index.to_series().diff().dt.days.le(7)
    out = {}
    for k in WINDOWS:
        u = z/z.shift(1).rolling(k).median()
        m = np.sqrt(u) if n==108 else u if n==109 else 1/u
        out[f'N{k}'] = m.where(ok)
    return pd.DataFrame(out)


def anchor(base,period,h):
    parts = []
    for i in (105,106,107):
        for k in (1,2,5):
            name = f'H{i}_L{k}'
            p = pd.read_parquet(DATA/f'krug_{i}/{name}_{period}_h{h}.parquet',
                                columns=[*base.columns,name])
            pd.testing.assert_frame_equal(base,p[base.columns],check_exact=True)
            parts.append(p[name].to_numpy())
    return np.mean(parts,axis=0)


def calculate(base,period,h,n):
    p = base.assign(P=anchor(base,period,h))
    hist = history(period)
    p['observed'] = p.date.map(hist.observed)
    if p.observed.ge(p.date+pd.Timedelta(hours=18,minutes=30)).any():
        raise ValueError('Неоконченный бар')
    weights = multipliers(hist,n)
    out = {}
    for rule in weights:
        m = p.date.map(weights[rule]).fillna(1.)
        out[rule] = p.assign(M=m,**{f'H{n}_{rule}':m*p.P})
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(108,109,110))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'N{k}' for k in WINDOWS],calculate,'завершённые бары, идея после full и 2019')
