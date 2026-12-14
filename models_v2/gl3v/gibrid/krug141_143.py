"""Денежный оборот и движение цены перед закрытием."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug111_113 import clean,DIR,XG,ENDS,source,KEY,WINDOWS
from .g005_outputs import DATA,run


def daily(raw):
    x = clean(raw)
    q = raw.set_index('timestamp').loc[x.index]
    if not (np.isfinite(q.volume)&q.volume.ge(0)).all():
        raise ValueError('Некорректный объём')
    x['u'] = q.close*q.volume
    x['move'] = x.r*x.u
    x['abs'] = x.r.abs()
    late = x.loc[x.index.hour*60+x.index.minute>=1050]
    day = x.groupby(x.index.normalize()).u.sum(min_count=24)
    g = late.groupby(late.index.normalize()).sum(min_count=4)
    u = g.u.where(g.u.gt(0)&day.reindex(g.index).gt(0))
    j = pd.DataFrame({141:u/day,142:g.move.abs()/u,143:g['abs']/u})
    return j.where(j.gt(0)&np.isfinite(j))


@lru_cache(None)
def indicators(period):
    end = pd.Timestamp(ENDS[period])+pd.Timedelta(days=1)
    data = {}
    for ticker in sorted(source(ENDS[period]).ticker.unique()):
        path = DIR/f'{ticker}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        bars = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',end)],columns=['timestamp','open','close','high','low','volume'])
        data[ticker] = daily(bars)
    return pd.concat(data,axis=1).sort_index()


def score(j,k):
    def one(x):
        a = x.dropna()
        return np.log(a/a.shift().rolling(k).median())
    z = pd.concat({name:one(x) for name,x in j.items()},axis=1).reindex(j.index)
    m = z.loc[z.count(axis=1)>=12].median(axis=1).reindex(z.index)
    return z.sub(m,axis=0).clip(0,np.log(4))


@lru_cache(None)
def lookup(period,n,k):
    j = indicators(period).xs(n,axis=1,level=1)
    return pd.concat(dict(score(j,k).items()),names=KEY)


@lru_cache(None)
def reference(period,h):
    return pd.read_parquet(DATA/f'krug_135/H135_E8_{period}_h{h}.parquet')


def warmup():
    for period in ENDS:
        indicators(period)
        for h in (1,5,22):
            reference(period,h)


def calculate(base,period,h,n):
    x = reference(period,h)
    pd.testing.assert_frame_equal(x[base.columns],base,check_exact=True)
    p = x[[*base.columns,'M','D','L']]
    idx = pd.MultiIndex.from_frame(p[KEY])
    out = {}
    for k in WINDOWS:
        z = lookup(period,n,k).reindex(idx).fillna(0.).to_numpy()
        out[f'N{k}'] = p.assign(Z=z,**{f'H{n}_N{k}':p.L*p.M*np.exp(z/8)+p.D})
    return out


def execute(n,check):
    run(n,check,[f'N{k}' for k in WINDOWS],calculate,'активность к закрытию, идея после full и 2019')
