"""Centered industry signals and direct horizon-specific transfers."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug453_455 import (source,warmup,K,run,regress,aligned,energy,
                          ratio,project,preflight as prior_checks)


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_center456.py'],check=True)
    prior_checks()


def risk(data):
    v = np.lib.stride_tricks.sliding_window_view(data,64,axis=0)
    a,y = v[:,7],v[:,8]
    aa = energy(a,a)
    r = y-ratio(energy(y,a),aa)*a
    z = ratio(r[:,63:]**2,energy(r,r)/63)
    return np.where(aa>0,np.log1p(np.minimum(z,9)),0)


@lru_cache(None)
def history(period):
    result = {}
    for ticker,d in aligned(period).items():
        mat = d.to_numpy()
        v = pd.DataFrame(np.column_stack((project(mat,455),risk(mat))),index=d.index[63:])
        result[ticker] = (v-v.shift().rolling(63).mean()).iloc[63:]
    return result


def signals(v,h,n):
    a = v.iloc[:,:3]
    if n==456:
        out = a.rolling(h).mean()
    elif n in (457,458):
        u = a.shift(h+1)
        prod = u*a if n==457 else u.mul(v.iloc[:,3],axis=0)
        out = a*(prod.rolling(252).sum()/(1+(u*u).rolling(252).sum()))
    else:
        raise ValueError(n)
    return out.iloc[252+h:]


def inputs(p,h,n,table):
    dates = np.full(len(p),np.datetime64('NaT','ns'))
    x = np.zeros((len(p),3))
    for ticker,ix in p.groupby('ticker').indices.items():
        d = signals(table[ticker],h,n)
        pos = d.index.searchsorted(p.date.iloc[ix],side='left')
        keep = pos>0
        dates[ix[keep]] = d.index.to_numpy()[pos[keep]-1]
        ok = keep&(dates[ix]>=p.date.to_numpy()[ix]-np.timedelta64(7,'D'))
        x[ix[ok]] = d.to_numpy()[pos[ok]-1]
    if (dates>=p.date.to_numpy()).any() or not np.isfinite(x).all():
        raise ValueError('Дата или значение')
    return p.assign(source_date=dates),x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = inputs(p,h,n,history(period))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'перенос риска отраслей после full и 2019')
