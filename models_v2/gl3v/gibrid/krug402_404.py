"""Локальная реакция разброса на все внутренние импульсы."""
import subprocess
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug375_377 import features, bars, market, source, ENDS, warmup, K, run, regress


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_response402.py'],check=True)


def parts(r,m,n):
    if n not in (402,403,404) or r.shape!=m.shape or r.shape[1]!=51 or not np.isfinite(r+m).all():
        raise ValueError('Неполные пары')
    a = r[:,3:-3]
    u = a*a
    den = u.sum(axis=1,keepdims=True)
    u = u/np.where(den>0,den,1.)
    z = np.lib.stride_tricks.sliding_window_view(abs(m if n==403 else r),3,axis=1)
    v = np.median(z,axis=2)
    before,after = v[:,:-4],v[:,4:]
    den = before+after
    d = (after-before)/np.where(den>0,den,1.)
    if n==404:
        d = np.roll(d,-22,axis=1)
    return np.column_stack([(u*q).sum(axis=1) for q in (d*(a<0),d*(a>0),abs(d))])


def daily(r,m,n):
    d = r.index.normalize()
    mins = (r.index-d).total_seconds()/60
    grid = np.arange(600,1101,10)
    if not mins.isin(grid).all() or not r.index.equals(m.index):
        raise ValueError('Сетка')
    def matrix(v):
        return v.to_frame('a').assign(day=d,minute=mins).pivot(
                 index='day',columns='minute',values='a').reindex(columns=grid)
    a,b = matrix(r),matrix(m)
    ok = np.isfinite(a+b).all(axis=1)
    z = parts(a[ok].to_numpy(),b[ok].to_numpy(),n)
    table = pd.DataFrame(z,index=a.index[ok]).dropna()
    return (table-table.shift().rolling(63).median()).dropna()


@lru_cache(None)
def history(end,n):
    r = bars(end)
    m = market(r)
    return {t:daily(r[t],m[t],n) for t in r}


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,history(ENDS[period],n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'изменение разброса после full и 2019')
