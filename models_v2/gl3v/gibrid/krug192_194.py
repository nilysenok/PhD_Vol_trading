"""Микроструктура завершённых сессий каждой бумаги."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug150_152 import K
from .krug159_161 import source
from .krug165_167 import slopes
from .krug186_188 import apply
from .krug111_113 import clean,DIR,XG,ENDS,KEY
from .g005_outputs import run


def daily(raw):
    x = clean(raw).sort_index()
    t = x.index.normalize()
    p = raw.set_index('timestamp').loc[x.index]
    v = p.close*p.volume
    if not (np.isfinite(v)&(v>=0)).all():
        raise ValueError('Оборот')
    total = v.groupby(t).transform('sum')
    count = x.r.groupby(t).size()
    rev = (x.r*x.r.groupby(t).shift()<0).groupby(t).sum()/(count-1)
    concentration = (v/total)**2
    zero = p.open.eq(p.close).groupby(t).mean()
    d = pd.DataFrame({192:rev,193:concentration.groupby(t).sum(),194:zero})
    return d.loc[(count>=24)&(v.groupby(t).sum()>0)]


@lru_cache(None)
def history(period):
    end = pd.Timestamp(ENDS[period])+pd.Timedelta(days=1)
    out = {}
    for ticker in sorted(source(period,1).ticker.unique()):
        path = DIR/f'{ticker}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        bars = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',end)],columns=['timestamp','open','close','high','low','volume'])
        out[ticker] = daily(bars)
    return out


def warmup():
    for period in ENDS:
        history(period)
        for h in (1,5,22):
            source(period,h)


def align(p,ind,n):
    x = np.zeros((len(p),3))
    for ticker,idx in p.groupby('ticker').indices.items():
        a = ind[ticker][n]
        base = a.rolling(252,1).mean()
        pos = a.index.searchsorted(p.date.iloc[idx],side='left')
        for c,k in enumerate((1,5,22)):
            x[idx,c] = np.r_[0.,4*(a.rolling(k,1).mean()-base).to_numpy()][pos]
    return x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = align(p,history(period),n)
    result = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':apply(p,j)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'ликвидность бумаги, идея после full и 2019')
