"""Односторонние контрасты и прогноз сохранения разных масштабов."""
import subprocess
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug159_161 import source,warmup,ENDS,K,run
from .krug273_275 import regress
from .state66 import source as raw


def levels(p,n):
    valid = np.isfinite(p.rv)&np.isfinite(p.jump)&p.rv.gt(0)&p.date.ge('2014-01-01')
    valid &= p.jump.between(0,p.rv)
    r = p.loc[valid].pivot(index='date',columns='ticker',values='rv').dropna().sort_index()
    if r.shape[1]!=17:
        raise ValueError('Состав')
    j = p.pivot(index='date',columns='ticker',values='jump').loc[r.index,r.columns]
    v = r.shift().rolling(22).median()
    if n==381:
        y = np.log1p((r-j)/v)
    elif n==382:
        y = np.log1p(j/v)
    elif n==383:
        z = np.log(r/v)
        y = z.sub(z.median(axis=1),axis=0)
    else:
        raise ValueError(n)
    return y.dropna()


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_memory381.py'],check=True)


def bands(y):
    a,b,c = [y.rolling(k).mean() for k in (4,16,64)]
    d = [(y-a).iloc[63:],(a-b).iloc[63:],(b-c).iloc[63:]]
    np.testing.assert_allclose(sum(d)+c.iloc[63:],y.iloc[63:],atol=1.e-14,rtol=1.e-14)
    return d


@lru_cache(None)
def history(period,n):
    return bands(levels(raw(ENDS[period]),n))


def memory(p,h,d):
    ix = d[0].index.searchsorted(p.date,side='left')
    dates = pd.Series(pd.DatetimeIndex([pd.NaT]).append(d[0].index)[ix],index=p.index)
    col = d[0].columns.get_indexer(p.ticker)
    if (col<0).any() or dates.ge(p.date).any():
        raise ValueError('Состав или дата')
    keep = (ix>=252+h)&((p.date-dates).dt.days.to_numpy()<=7)
    x = np.zeros((len(p),3))
    for j,f in enumerate(d):
        lag = f.shift(h)
        rho = (lag*f).rolling(252).sum()/(1+(lag*lag).rolling(252).sum())
        x[keep,j] = (rho*f).to_numpy()[ix[keep]-1,col[keep]]
    if not np.isfinite(x).all():
        raise ValueError('Неполная история')
    return p.assign(source_date=dates),x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = memory(p,h,history(period,n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'дневные контрасты после full и 2019')
