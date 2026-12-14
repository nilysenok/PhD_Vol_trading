"""Rejected intrabar extremes and their persistence."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug396_398 import (features,source,ENDS,warmup,K,run,regress,DIR,XG,
                          center,universe,classify,preflight as prior)


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_wicks495.py'],check=True)
    prior()


def measure(o,c,h,l,n):
    u = np.log(h/np.maximum(o,c))
    d = np.log(np.minimum(o,c)/l)
    v = (np.log(h/l)**2).sum(1,keepdims=True)
    if n==495:
        terms = u*u,d*d,2*u*d
    elif n==496:
        terms = u[:,:-1]*u[:,1:],d[:,:-1]*d[:,1:],u[:,:-1]*d[:,1:]+d[:,:-1]*u[:,1:]
    elif n==497:
        u,d = u[:,:-1],d[:,:-1]
        a = np.minimum(u,np.maximum(0,np.log(c[:,1:]/h[:,:-1])))
        b = np.minimum(d,np.maximum(0,np.log(l[:,:-1]/c[:,1:])))
        terms = a*a,b*b,(u-a)**2+(d-b)**2
    else:
        raise ValueError(n)
    return np.column_stack([t.sum(1) for t in terms])/np.where(v>0,v,1.)


def daily(raw,n):
    p = raw.set_index('timestamp').loc[classify(raw).index].sort_index()
    minutes = (p.index-p.index.normalize()).total_seconds()/60
    if not minutes.isin(np.arange(600,1101,10)).all():
        raise ValueError('Сетка')
    p = p[p.groupby(p.index.normalize()).open.transform('size')==51]
    days = p.index.normalize().unique()
    return pd.DataFrame(measure(*(p[k].to_numpy().reshape(-1,51)
                        for k in ('open','close','high','low')),n),index=days)


@lru_cache(None)
def history(end,n):
    out = {}
    for ticker in sorted(universe(end).ticker.unique()):
        path = DIR/f'{ticker}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        v = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))],
               columns=['timestamp','open','close','high','low'])
        out[ticker] = center(daily(v,n))
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,history(ENDS[period],n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'форма свечи после full и 2019')
