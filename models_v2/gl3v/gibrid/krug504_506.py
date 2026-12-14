"""Динамика относительного риска по завершённым барам."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from .krug111_113 import clean,DIR,XG
from .state66 import source as raw
from .krug159_161 import source,warmup,ENDS,K,run
from .krug150_152 import sums


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_phase504.py','tests/gl3v_gibrid/test_liquidity505.py','tests/gl3v_gibrid/test_carry506.py'],check=True)


@lru_cache(None)
def bars(period):
    end = pd.Timestamp(ENDS[period])
    if end>pd.Timestamp('2026-02-03'):
        raise ValueError('Граница')
    frames = {}
    for ticker in sorted(raw(ENDS[period]).ticker.unique()):
        path = DIR/f'{ticker}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        a = pd.read_parquet(path,columns=['timestamp','open','close','high','low'],
                filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
                         ('timestamp','<',end+pd.Timedelta(days=1))])
        frames[ticker] = clean(a).r
    return pd.concat(frames,axis=1).sort_index().dropna()


def phases(r):
    if r.shape[1]!=17 or not np.isfinite(r).all():
        raise ValueError('Панель')
    w = r*r
    if len(r)<24 or (w.sum(axis=0)<=0).any():
        return None
    q = w/w.sum(axis=0)
    m = (q.sum(axis=1,keepdims=True)-q)/16
    return np.maximum(0,np.column_stack([(q-m)[:len(q)//2].sum(axis=0),
                  (m-q)[-6:].sum(axis=0),(m[:-1]*q[1:]-q[:-1]*m[1:]).sum(axis=0)]))


def calendar(r,fn):
    if not r.index.is_unique or not r.index.is_monotonic_increasing or not r.columns.is_unique:
        raise ValueError('Порядок')
    dates,x = [],[np.zeros((17,3))]
    for day,frame in r.groupby(r.index.normalize()):
        z = fn(np.ascontiguousarray(frame.to_numpy()))
        if z is not None:
            dates.append(day)
            x.append(z)
    return pd.DatetimeIndex(dates),r.columns,np.stack(x)


@lru_cache(None)
def features(period,n):
    return calendar(bars(period),{504:phases}[n])


def align(p,info):
    dates,names,x = info
    pos = dates.searchsorted(p.date,side='left')
    col = names.get_indexer(p.ticker)
    if (col<0).any():
        raise ValueError('Бумага')
    return x[pos,col]


def predict(p,x,n,signs):
    if not np.isfinite(x).all() or x.min()<0 or x.max()>1+1e-14:
        raise ValueError('Шкала')
    out = {}
    for i,k in enumerate(K):
        z = x[:,i]
        t = dict(xy=z*(p.rv/p.H152_P22-1),xx=z*z)
        a,b = sums(p,t)
        c,d = sums(p,t,('ticker',))
        u = (c+17*a/(17+b))/(17+d)
        beta = np.clip(u,-.5,0) if signs[i]<0 else np.maximum(0,u)
        delta = z*beta
        out[f'P{k}'] = p.assign(**{f'x{j+1}':x[:,j] for j in range(3)},
                       **{f'b{j+1}':beta if j==i else 0. for j in range(3)},
                       B=np.log1p(delta),**{f'H{n}_P{k}':p.H152_P22*(1+delta)})
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    if n==506:
        from .liquidity505 import signals
        from .carry506 import history
        return predict(p,signals(p,history(period)),n,(-1,1,1))
    if n==505:
        from .liquidity505 import signals,history
        return predict(p,signals(p,history(period)),n,(-1,1,1))
    return predict(p,align(p,features(period,n)),n,{504:(-1,1,1)}[n])


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'время реакции, гипотезы после full и 2019')
