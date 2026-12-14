"""Декомпозиция по совпадающим движениям в течение дня."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from .krug159_161 import ENDS,K,source,warmup,run
from .state66 import source as raw
from .krug504_506 import bars
from .krug507_509 import kernel,predict


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_factor510.py'],check=True)


def project(y,m):
    yy = (y*y).sum(axis=0)
    mm = (m*m).sum(axis=0)
    xy = (y*m).sum(axis=0)
    return np.clip(np.divide(xy*xy,yy*mm,out=np.zeros_like(xy,dtype=float),where=(yy*mm)>0),0.,1.)


def exposure(y):
    if y.shape[1]!=17 or not np.isfinite(y).all():
        raise ValueError('Вселенная')
    if len(y)<24 or ((y*y).sum(axis=0)<=0).any():
        return None
    # Прямое исключение имени до суммирования.
    m = np.column_stack([np.delete(y,i,axis=1).mean(axis=1) for i in range(17)])
    return project(y,m)


def series(r,fn):
    if not r.index.is_unique or not r.index.is_monotonic_increasing or not r.columns.is_unique:
        raise ValueError('Даты и имена')
    data = {}
    for d,frame in r.groupby(r.index.normalize()):
        s = fn(np.ascontiguousarray(frame.to_numpy()))
        if s is not None:
            data[d] = s
    return pd.DataFrame.from_dict(data,orient='index',columns=r.columns)


@lru_cache(None)
def history(period,n):
    return series(bars(period),{510:exposure}[n])


def factor(y,s,w):
    high = y*s
    own = y*(1-s)
    z = w*w/(w*w).sum()
    shared = (high*w).sum(axis=1)
    return np.column_stack([shared+own.mean(axis=1),
                    (high*z+own*w).sum(axis=1),
                    shared+(np.sqrt(own)*w).sum(axis=1)**2+np.sqrt(own).var(axis=1)])


def levels(p,a,d,h,fn):
    b = a.pivot(index='date',columns='ticker',values='rv').reindex(d.index)
    out = np.zeros((len(p),3))
    ok = np.zeros(len(p),dtype=bool)
    for t,idx in p.groupby('ticker').indices.items():
        y = b[t]
        usable = y[np.isfinite(y)&y.gt(0)]
        pos = usable.index.searchsorted(p.date.iloc[idx],side='left')
        keep = pos>=252
        ix = idx[keep]
        if not len(ix):
            continue
        take = pos[keep,None]-1-np.arange(252)
        ok[ix] = True
        out[ix] = fn(usable.to_numpy()[take],d.loc[usable.index,t].to_numpy()[take],kernel(h))
    return out,ok


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return predict(p,*levels(p,raw(ENDS[period]),history(period,n),h,{510:factor}[n]),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'проекция доходностей, после full и 2019')
