"""Матрицы переходов между четырьмя наблюдаемыми режимами."""
from functools import lru_cache
import sys

import numpy as np
import pandas as pd

from .krug159_161 import source,warmup,ENDS,K,run
from .krug273_275 import regress
from .state66 import source as raw
from .g005_outputs import ROOT,DATA
from .round_report import save


def regimes(p,n):
    valid = np.isfinite(p.rv)&np.isfinite(p.jump)&p.rv.gt(0)&p.date.ge('2014-01-01')
    rv = p.loc[valid].pivot(index='date',columns='ticker',values='rv').dropna().sort_index()
    if rv.shape[1]!=17:
        raise ValueError('Состав')
    level = (rv>rv.shift().rolling(22).median()).astype(int).iloc[22:]
    if n==327:
        return (2*level+level.shift()).iloc[1:].astype(int)
    if n==328:
        jumps = p.pivot(index='date',columns='ticker',values='jump').loc[level.index,level.columns]
        return 2*level+(jumps>=rv.loc[level.index]/2).astype(int)
    if n==329:
        return (2*level).add((level.sum(axis=1)>8).astype(int),axis=0)
    raise ValueError(n)


def probabilities(s):
    pairs = s[:-1]*4+s[1:]
    count = np.zeros((*s.shape,16),dtype=np.int64)
    count[1:] = np.eye(16,dtype=np.int64)[pairs]
    cnt = count.cumsum(axis=0).reshape(*s.shape,4,4)
    total = cnt.sum(axis=1,keepdims=True)
    prior = (total+1)/(total.sum(axis=-1,keepdims=True)+4)
    return (cnt+17*prior)/(cnt.sum(axis=-1,keepdims=True)+17)


@lru_cache(None)
def history(period,n):
    states = regimes(raw(ENDS[period]),n)
    return states,probabilities(states.to_numpy())


def memory(p,h,states,prob):
    idx = states.index.searchsorted(p.date,side='left')-1
    dates = pd.Series(pd.DatetimeIndex([pd.NaT]).append(states.index)[idx+1],index=p.index)
    col = states.columns.get_indexer(p.ticker)
    if (col<0).any() or dates.ge(p.date).any():
        raise ValueError('Состав или дата')
    ok = idx>=0
    x = np.zeros((len(p),3))
    now = np.full(len(p),-1)
    ix = idx[ok],col[ok]
    now[ok] = states.to_numpy()[ix]
    mat = np.linalg.matrix_power(prob[ix],h+1)
    def take(v):
        return np.column_stack([v[:,2]+v[:,3],v[:,1]+v[:,3],v[:,3]])
    x[ok] = take(mat[np.arange(len(mat)),now[ok]])-take(mat[:,0])
    return p.assign(source_date=dates,stateNow=now),x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = memory(p,h,*history(period,n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'переходы по сессиям, после full и 2019')


if __name__=='__main__':
    n = int(sys.argv[1])
    rows = []
    for h in (1,5,22):
        path = DATA/f'krug_{n}/H{n}_P22_T2019_h{h}.parquet'
        if n>=588:
            from .compact588 import read_registered
            p = read_registered(path)
        else:
            p = pd.read_parquet(path)
        for i in (1,2,3):
            x = p[f'x{i}']
            rows.append(dict(h=h,channel=f'x{i}',mean_x=x.abs().mean(),
                             mean_abs=(x*p[f'b{i}']).abs().mean()))
    save(ROOT/f'deep_{n}/CHANNELS.csv',pd.DataFrame(rows).to_csv(index=False),'--check' in sys.argv)
