"""Компенсация вогнутого преобразования и предсказуемый масштаб."""
import subprocess
import sys
import numpy as np
import pandas as pd

from .krug411_413 import inputs,source,warmup,run,K,regress


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_center414.py'],check=True)


def scores(z,n):
    valid = np.isfinite(z)
    if np.isinf(z).any() or (z[valid]<=0).any():
        raise ValueError('Отношение')
    def past(x):
        return np.vstack((np.zeros((1,17)),np.cumsum(np.where(valid,x,0.),axis=0)[:-1]))
    count = past(valid)
    if n==416:
        scale = np.sqrt((17+past(z*z))/(17+count))
        return (z-1)/(1+scale)
    s = (z-1)/(z+1)
    j = (z-1)**2/(2*(z+1))
    np.testing.assert_allclose(s+j,(z-1)/2,rtol=1.e-13,atol=1.e-15)
    total = past(j)
    pooled = total.sum(axis=1,keepdims=True)/(17+count.sum(axis=1,keepdims=True))
    if n==414:
        return s+pooled
    if n==415:
        return s+(total+17*pooled)/(17+count)
    raise ValueError(n)


def levels(stream,h,n):
    if not stream.tp.gt(stream.date).all():
        raise ValueError('Хронология')
    frame = stream.assign(z=stream.rv/stream.H152_P22).pivot(
        index='tp',columns='ticker',values='z').sort_index()
    if frame.shape[1]!=17 or frame.count().sum()!=len(stream):
        raise ValueError('Поток')
    s = scores(frame.to_numpy(),n)
    alpha = 1/np.sqrt(1+h)
    out = np.zeros_like(s)
    u = np.zeros(17)
    for i,x in enumerate(s):
        u = np.where(np.isnan(x),u,(1-alpha)*u+alpha*x)
        out[i] = u
    if not np.isfinite(out).all():
        raise ValueError('Уровень')
    return pd.DataFrame(out,index=frame.index,columns=frame.columns)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = inputs(p,levels(p,h,n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'компенсация вогнутости после full и 2019')
