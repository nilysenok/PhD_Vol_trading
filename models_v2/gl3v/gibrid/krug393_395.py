"""Разложение дневного риска с заранее оценёнными коэффициентами."""
import subprocess
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug375_377 import features, bars, market, source, ENDS, warmup, K, run, regress


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_factors393.py'],check=True)


def parts(r,m,n):
    if r.shape!=m.shape or r.shape[1]!=51 or not np.isfinite(r+m).all():
        raise ValueError('Неполные пары')
    def window(a):
        return np.lib.stride_tricks.sliding_window_view(a,22,axis=0)[:-1].transpose(0,2,1).reshape(len(a)-22,-1)
    if len(r)<=22:
        return np.zeros((0,3))
    x = window(m)
    y = window(r)
    v = (y*y).sum(axis=1)/22
    def beta(mask,default):
        d = np.sum(x*x*mask,axis=1)
        return np.divide(np.sum(x*y*mask,axis=1),d,out=default.copy(),where=d>0)
    all_b = beta(True,np.zeros(len(v)))
    if n==393:
        b = all_b[:,None]
    else:
        if n==394:
            mask,now = x<0,m[22:]<0
        elif n==395:
            bound = np.median(abs(x),axis=1)[:,None]
            mask,now = abs(x)>bound,abs(m[22:])>bound
        else:
            raise ValueError(n)
        b = np.where(now,beta(mask,all_b)[:,None],beta(~mask,all_b)[:,None])
    f = b*m[22:]
    e = r[22:]-f
    a = np.column_stack([z.sum(axis=1) for z in (f*f,e*e,2*f*e)])
    np.testing.assert_allclose(a.sum(axis=1),(r[22:]**2).sum(axis=1),atol=1.e-14,rtol=1.e-12)
    return a/np.where(v>0,v,np.nan)[:,None]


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
    table = pd.DataFrame(z,index=a.index[ok][22:]).dropna()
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
    return regress(q,x.clip(-2,2),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'экспозиция к рынку после full и 2019')
