"""Расхождение между изменениями RVI и реализованной вариацией акций."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug108_110 import history
from .krug159_161 import source,warmup as load,ENDS,run,K
from .state66 import source as raw
from .krug273_275 import regress


def drivers(rvi,rv):
    if rv.shape[1]!=17 or rv.index.has_duplicates or rvi.index.has_duplicates:
        raise ValueError('Состав и даты')
    a = rv.where(np.isfinite(rv)&rv.gt(0)).dropna().sort_index()
    a = a.loc[a.index.isin(rvi.index)]
    m = a.median(axis=1)
    y = 2*np.log(rvi.reindex(m.index))-np.log(m)
    v = y.diff()
    gaps = y.index.to_series().diff().dt.days
    x = pd.DataFrame(dict(u=y-y.shift().rolling(22).median(),v=v,a=v.diff(),
                          good=gaps.le(7)&gaps.shift().le(7)))
    q = np.log(a.div(m,axis=0))
    return x,q-q.shift().rolling(22).median()


@lru_cache(None)
def prepare(period):
    p = raw(ENDS[period])
    return drivers(history(period).r,p.pivot(index='date',columns='ticker',values='rv'))


def warmup():
    load()
    for period in ENDS:
        prepare(period)


def features(p,x,q,n):
    pos = x.index.searchsorted(p.date,side='left')-1
    dates = pd.Series(pd.DatetimeIndex([pd.NaT]).append(x.index)[pos+1],index=p.index)
    if dates.ge(p.date).any():
        raise ValueError('Будущая дата')
    result = np.zeros((len(p),3))
    ok = (dates.notna()&(p.date-dates).dt.days.le(7)).to_numpy()
    ix = np.flatnonzero(ok)
    cur = x.iloc[pos[ix]]
    ix = ix[(cur.good & cur.u.notna()).to_numpy()]
    u,v,a = x.iloc[pos[ix]][['u','v','a']].to_numpy().T
    if n==325:
        values = np.column_stack((u.clip(min=0),u.clip(max=0),np.where(u*v>0,v,0.)))
    else:
        values = np.column_stack((u,v,a))
        if n==326:
            col = q.columns.get_indexer(p.ticker.iloc[ix])
            if (col<0).any():
                raise ValueError('Бумага')
            values *= q.to_numpy()[pos[ix],col,None]
    result[ix] = values.clip(-2,2)
    return dates,result


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    date,x = features(p,*prepare(period),n)
    return regress(p.assign(source_date=date),x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'расхождение RVI, идея после full и 2019')


if __name__=='__main__':
    import sys
    from .g005_outputs import ROOT,DATA
    from .round_report import save

    n = int(sys.argv[1])
    d = pd.read_parquet(DATA/f'krug_{n}/H{n}_P22_T2019_h22.parquet')
    a = pd.DataFrame([dict(channel=f'x{i}',mean_abs=(d[f'x{i}']*d[f'b{i}']).abs().mean())
                      for i in (1,2,3)])
    save(ROOT/f'deep_{n}/CHANNELS.csv',a.to_csv(index=False),'--check' in sys.argv)
