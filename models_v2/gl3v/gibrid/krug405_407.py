"""Движение на границе баров одной сессии."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from .krug309_311 import DIR,XG,universe,clean
from .krug375_377 import features,market,source,ENDS,warmup,K,run,regress
from .krug396_398 import center


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_gap405.py'],check=True)


def complete(v):
    x = clean(v)
    a = v.set_index('timestamp').loc[x.index].sort_index()
    mins = (a.index-a.index.normalize()).total_seconds()/60
    if not mins.isin(np.arange(600,1101,10)).all():
        raise ValueError('Сетка')
    day = a.index.normalize()
    a = a[a.groupby(day).open.transform('size')==51]
    p = a.groupby(a.index.normalize()).close.shift()
    g = np.log(a.open/p)
    r = np.log(a.close/a.open)
    np.testing.assert_allclose(g+r,np.log(a.close/p),atol=1.e-14,rtol=1.e-12)
    return pd.DataFrame(dict(g=g,r=r,prev=r.groupby(a.index.normalize()).shift())).dropna()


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
        data[ticker] = complete(v)
    m = market(pd.concat({t:v.g for t,v in data.items()},axis=1))
    return {t:v.assign(m=m[t]).dropna() for t,v in data.items()}


def daily(a,n):
    if n not in (405,406,407):
        raise ValueError(n)
    g,r = a.g,(a.prev if n==406 else a.r)
    if n==407:
        e = g-a.m
        b,c,d = a.m**2,e**2,2*e*r
    else:
        z = 2*g*r
        b,c,d = g**2,z*(g<0),z*(g>0)
    k = a.index.normalize()
    if not a.groupby(k).size().eq(50).all():
        raise ValueError('Неполная сессия')
    sums = pd.DataFrame(dict(b=b,c=c,d=d,v=g*g+r*r)).groupby(k).sum()
    result = sums[['b','c','d']].div(sums.v.where(sums.v>0,1.),axis=0)
    return result.where(sums.v>0,0.,axis=0)


@lru_cache(None)
def history(end,n):
    return {t:center(daily(a,n)) for t,a in panels(end).items()}


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,history(ENDS[period],n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'между свечами после full и 2019')
