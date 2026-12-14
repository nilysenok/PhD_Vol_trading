"""Индивидуальные ошибки внутри завершённой общей даты."""
import subprocess
import sys
import numpy as np
import pandas as pd

from .krug411_413 import source,warmup,run,K,regress


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_relative417.py'],check=True)


def relative(z,n):
    if z.shape[1]!=17 or not np.isfinite(z).all() or (z<=0).any():
        raise ValueError('Панель')
    if n==417:
        u = z/z.mean(axis=1,keepdims=True)-1
    elif n==418:
        q = np.maximum(z-1,0.)
        m = q.mean(axis=1,keepdims=True)
        u = (q-m)/(1+m)
    elif n==419:
        u = (pd.DataFrame(z).rank(axis=1).to_numpy()-9)/8
    else:
        raise ValueError(n)
    np.testing.assert_allclose(u.mean(axis=1),0.,atol=1.e-14)
    return u


def features(p,h,n):
    if not p.tp.gt(p.date).all():
        raise ValueError('Хронология')
    frame = p.assign(z=p.rv/p.H152_P22).pivot(
        index='tp',columns='ticker',values='z').sort_index().dropna()
    u = relative(frame.to_numpy(),n)
    alpha = 1/np.sqrt(1+h)
    v = np.zeros((len(frame)+1,17))
    d = np.zeros(len(frame)+1)
    for i,x in enumerate(u):
        v[i+1] = (1-alpha)*v[i]+alpha*x
        d[i+1] = (1-alpha)*d[i]+alpha*np.mean(abs(x))
    loc = frame.index.searchsorted(p.date,side='left')
    dates = np.r_[np.datetime64('NaT','ns'),frame.index.to_numpy()][loc]
    if (dates>=p.date.to_numpy()).any():
        raise ValueError('Будущее')
    a = v[loc,frame.columns.get_indexer(p.ticker)]
    b = abs(a)-abs(v).mean(axis=1)[loc]
    return p.assign(source_date=dates),np.column_stack([a,b,a*d[loc]])


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,n)
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'относительная ошибка после full и 2019')
