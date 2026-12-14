"""Индивидуальные и общерыночные индикаторы по десятиминутным свечам."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug108_110 import XG, WINDOWS, ENDS, anchor
from .state66 import source,design,KEY

DIR = XG/'moex_discovery/data/dataset_final/01_stocks/candles_10m'


def clean(raw):
    t = raw.timestamp
    if t.duplicated().any():
        raise ValueError('Повторы времени внутри бумаги')
    mins = (t-t.dt.normalize()).dt.total_seconds()/60
    p = raw.loc[mins.between(600,1100)].copy()
    a = p[['open','close','high','low']]
    if p.high.lt(p.low).any() or not (np.isfinite(a)&a.gt(0)).all(axis=None):
        raise ValueError('Нарушена шкала свечей')
    return pd.DataFrame(dict(sq=np.log(p.high/p.low)**2/(4*np.log(2)),r=np.log(p.close/p.open),
                             stamp=p.timestamp)).set_index('stamp')


def sums(values):
    g = values.groupby(values.index.normalize())
    s = g.sum(min_count=24)
    return s.where(s.gt(0))


@lru_cache(None)
def indicators(period,n):
    return indicators_until(ENDS[period],n)


def indicators_until(end,n):
    data = {}
    for ticker in sorted(source(end).ticker.unique()):
        path = DIR/f'{ticker}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        bars = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))],
               columns=['timestamp','open','close','high','low'])
        data[ticker] = clean(bars)['sq' if n==111 else 'r']
    matrix = pd.concat(data,axis=1).sort_index()
    if n==111:
        return sums(matrix)
    med = matrix.median(axis=1).where(matrix.count(axis=1)>=12)
    if n==112:
        return sums(matrix.sub(med,axis=0).pow(2))
    return sums(med.pow(2)).to_frame('market')


def relative(j,k):
    def one(series):
        x = series.dropna()
        return x/x.shift().rolling(k).median()
    return pd.concat({name:one(col) for name,col in j.items()},axis=1)


def reference(raw,keys,n):
    grid = pd.MultiIndex.from_product([raw.ticker.unique(),keys.date.unique()],names=KEY).to_frame(index=False)
    x = design(raw,grid)
    x['d5'] = x.d5.where(np.isfinite(x.d5))
    if n==113:
        by = x.groupby('date').d5
        return np.exp(keys.date.map(by.median().where(by.count().ge(12))))
    return np.exp(keys[KEY].merge(x[KEY+['d5']],on=KEY,how='left',validate='one_to_one').d5)


def calculate(base,period,h,n):
    p = base.assign(P=anchor(base,period,h))
    p['Z'] = reference(source(ENDS[period]),p,n)
    out = {}
    for k in WINDOWS:
        u = relative(indicators(period,n),k)
        if n==113:
            x = p.date.map(u.market)
        else:
            long = u.rename_axis(index='date',columns='ticker').stack().rename('value')
            x = long.reindex(pd.MultiIndex.from_frame(p[['date','ticker']])).reset_index(drop=True)
        m = (x/p.Z).clip(.25,4).pow(.25).fillna(1.)
        out[f'N{k}'] = p.assign(X=x,M=m,**{f'H{n}_N{k}':m*p.P})
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(111,112,113))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'N{k}' for k in WINDOWS],calculate,'синхронные свечи, идея после full и 2019')
