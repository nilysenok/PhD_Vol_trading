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


def asymmetric(y):
    s = exposure(y)
    if s is None:
        return None
    m = np.column_stack([np.delete(y,i,axis=1).mean(axis=1) for i in range(17)])
    down = project(y,np.minimum(m,0.))
    up = project(y,np.maximum(m,0.))
    return np.column_stack([s,down,np.clip(up+down-s,0.,1.-s)])


def sign_memory(y,s,w):
    common,down,kink = np.moveaxis(s,2,0)
    z = w*w/(w*w).sum()
    def fast(a):
        return (y*a*z+y*(1-a)*w).sum(axis=1)
    return np.column_stack([fast(down),fast(kink),
        (y*common*z+y*(1-common-kink)*w).sum(axis=1)+(y*kink).mean(axis=1)])


def intraday(y,times):
    s = exposure(y)
    if s is None:
        return None
    m = np.column_stack([np.delete(y,i,axis=1).mean(axis=1) for i in range(17)])
    early = ((times-times.normalize())<pd.Timedelta(minutes=850))[:,None]
    q = np.zeros_like(m)
    ix = times.get_indexer(times-pd.Timedelta(minutes=10))
    q[ix>=0] = m[ix[ix>=0]]
    mm = (m*m).sum(axis=0)
    v = q-m*np.divide((m*q).sum(axis=0),mm,out=np.zeros_like(mm),where=mm>0)
    small = (v*v).sum(axis=0)<=1.e-12*(q*q).sum(axis=0)
    k = np.where(small,0.,np.minimum(1-s,project(y,v)))
    return np.column_stack([project(y,m*early),project(y,m*~early),k])


def time_memory(y,s,w):
    early,late,lag = np.moveaxis(s,2,0)
    z = w*w/(w*w).sum()
    def fast(a):
        return (y*a*z+y*(1-a)*w).sum(axis=1)
    return np.column_stack([(w*y*early).sum(axis=1)+(y*(1-early)).mean(axis=1),
                            fast(late),fast(lag)])


def series(r,fn):
    if not r.index.is_unique or not r.index.is_monotonic_increasing or not r.columns.is_unique:
        raise ValueError('Даты и имена')
    data = {}
    for d,frame in r.groupby(r.index.normalize()):
        a = np.ascontiguousarray(frame.to_numpy())
        s = fn(a,frame.index) if fn is intraday else fn(a)
        if s is not None:
            data[d] = list(s)
    return pd.DataFrame.from_dict(data,orient='index',columns=r.columns)


@lru_cache(None)
def history(period,n):
    return series(bars(period),{510:exposure,511:asymmetric,512:intraday}[n])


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
        out[ix] = fn(usable.to_numpy()[take],np.stack(d.loc[usable.index,t].to_numpy())[take],kernel(h))
    return out,ok


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return predict(p,*levels(p,raw(ENDS[period]),history(period,n),h,{510:factor,511:sign_memory,512:time_memory}[n]),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'проекция доходностей, после full и 2019')
