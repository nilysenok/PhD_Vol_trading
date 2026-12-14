"""Связи отклонений рисков с оценкой сети до наблюдаемого дня."""
import subprocess
import sys
from functools import lru_cache
import numpy as np
import pandas as pd

from .krug375_377 import features,source,ENDS,warmup,K,run,regress
from .state66 import source as raw


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_network420.py'],check=True)


def normalized(a):
    dev = a-a.mean(axis=-2,keepdims=True)
    norm = np.linalg.norm(dev,axis=-2,keepdims=True)
    return np.divide(dev,norm,out=np.zeros_like(dev),where=np.ptp(a,axis=-2,keepdims=True)>0)


def weights(a,n,h):
    if n==422:
        w = np.einsum('tni,tnj->tij',normalized(a[:,h:]),normalized(a[:,:-h]))
    elif n in (420,421):
        z = normalized(a)
        w = np.einsum('tni,tnj->tij',z,z)
        if n==421:
            p = np.linalg.inv(w+(17/252)*np.eye(17))
            d = np.sqrt(p.diagonal(axis1=1,axis2=2))
            w = -p/(d[:,:,None]*d[:,None,:])
    else:
        raise ValueError(n)
    if not np.isfinite(w).all() or np.max(abs(w))>1+1.e-12:
        raise ValueError('Границы связи')
    ix = np.arange(17)
    w[:,ix,ix] = 0.
    return w


def build(rv,n,h,transform=None):
    rv = rv.sort_index()
    ok = rv.gt(0)&np.isfinite(rv)
    a = rv.loc[ok.all(axis=1)&(rv.index!=pd.Timestamp('2015-01-20'))]
    y = np.log(a/a.shift().rolling(22).median()).dropna()
    e = y.sub(y.median(axis=1),axis=0)
    if a.shape[1]!=17 or len(y)<=252:
        raise ValueError('Нужны полные дни')
    if n==421:
        from .precision421 import precise
        channels = precise(y.to_numpy(),e.to_numpy())
        return {t:pd.DataFrame(channels[:,i],index=e.index[252:]) for i,t in enumerate(rv.columns)}
    windows = np.lib.stride_tricks.sliding_window_view(
        (e if n==422 else y).to_numpy(),252,axis=0)[:-1].swapaxes(1,2)
    w = weights(windows,n,h)
    if transform is not None:
        w = transform(w)
    now = e.to_numpy()[252:]
    def avg(v):
        den = v.sum(axis=2)
        return np.divide((v*now[:,None,:]).sum(axis=2),den,
                         out=np.zeros_like(den),where=den>1.e-12)
    channels = np.stack((avg(w.clip(min=0)),avg((-w).clip(min=0)),now),axis=2)
    return {t:pd.DataFrame(channels[:,i],index=e.index[252:]) for i,t in enumerate(rv.columns)}


@lru_cache(None)
def history(end,n,h):
    p = raw(end)
    return build(p[p.date.ge('2014-01-01')].pivot(index='date',columns='ticker',values='rv'),n,h)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,history(ENDS[period],n,h if n==422 else 1))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'сеть рисков после full и 2019')
