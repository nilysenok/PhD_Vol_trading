"""Возврат к открытию и неизменная цена в десятиминутном баре."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from .krug309_311 import DIR, XG, universe, clean
from .krug375_377 import features,market,source,ENDS,warmup,K,run,regress


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_flat396.py'],check=True)


def classify(v):
    s = clean(v)
    a = v.set_index('timestamp').loc[s.index]
    for key in ['open','close']:
        if not a[key].between(a.low,a.high).all():
            raise ValueError('Границы свечи')
    f = a.high.eq(a.low).astype(float)
    z = a.open.eq(a.close).astype(float)
    return pd.DataFrame(dict(F=f,R=z-f,Z=z))


@lru_cache(None)
def panels(end):
    data = {}
    for ticker in sorted(universe(end).ticker.unique()):
        path = DIR/f'{ticker}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        v = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))],
               columns=['timestamp','open','close','high','low'])
        data[ticker] = classify(v)
    return pd.concat(data,axis=1).sort_index()


def daily(a,n):
    d = a.index.normalize()
    mins = (a.index-d).total_seconds()/60
    grid = np.arange(600,1101,10)
    if not mins.isin(grid).all() or a.index.has_duplicates:
        raise ValueError('Сетка')
    b = a.dropna().sort_index()
    b = b[b.groupby(b.index.normalize()).F.transform('size')==51]
    days = b.index.normalize().unique()
    x = b[['F','R','Z']].to_numpy().reshape(len(days),51,3)
    if n==396:
        z = x.mean(axis=1)
        z[:,2] = x[:,-17:,2].mean(axis=1)-x[:,:17,2].mean(axis=1)
    elif n==397:
        k = x.sum(axis=1)
        z = (x[:,1:]*x[:,:-1]).mean(axis=1)-k*(k-1)/2550
    elif n==398:
        z = x.mean(axis=1)
    else:
        raise ValueError(n)
    return pd.DataFrame(z,index=days)


def center(a):
    return (a-a.shift().rolling(63).median()).dropna()


@lru_cache(None)
def history(end,n):
    p = panels(end)
    if n==398:
        p = pd.concat({k:v-market(v) for k in ['F','R','Z']
                      for v in [p.xs(k,axis=1,level=1)]},axis=1).swaplevel(axis=1)
    return {t:center(daily(p[t],n)) for t in p.columns.levels[0]}


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,history(ENDS[period],n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'активность цены после full и 2019')
