"""Сезонность уведомлений по календарным годовщинам."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug150_152 import K,ENDS
from .krug159_161 import source
from .krug165_167 import slopes
from .krug168_170 import feed
from .disclosure_state import audit
from .g005_outputs import run


def annual(p,d,h):
    names = pd.Index(sorted(p.ticker.unique()))
    if len(names)!=17:
        raise ValueError('Ожидалось 17 бумаг')
    dates = pd.DatetimeIndex(p.date.unique()).sort_values()
    q = pd.DatetimeIndex(np.busday_offset(dates.to_numpy(dtype='datetime64[D]'),h,roll='backward'))
    a = np.zeros((len(dates),17,3,3))
    for j in range(3):
        targets = q-pd.DateOffset(years=j+1)
        if not (targets+pd.Timedelta(days=31)<dates).all():
            raise ValueError('Окно еще не закончилось')
        for (symbol,kind),g in d.groupby(['ticker','kind']):
            t = pd.DatetimeIndex(g.known).sort_values()
            i = t.searchsorted(targets)
            lo = t.take(np.maximum(i-1,0))
            hi = t.take(np.minimum(i,len(t)-1))
            delta = np.minimum(abs((lo-targets).days),abs((hi-targets).days))
            a[:,names.get_loc(symbol),kind,j] = np.where(delta<32,np.exp(-delta/7.),0)
    rows = dates.get_indexer(p.date)
    own = a[rows,names.get_indexer(p.ticker)]
    total = a[:,:,0,:].sum(axis=(1,2))
    peers = (total[rows]-own[:,0,:].sum(1))/48
    return {180:own.max(2),181:own.mean(2),182:np.column_stack((own[:,0,0],own[:,0,1:].mean(1),peers))}


@lru_cache(None)
def indicators(period,h):
    return annual(source(period,h),feed(period),h)


def warmup():
    audit()
    for period in ENDS:
        for h in (1,5,22):
            indicators(period,h)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = indicators(period,h)[n]
    result = {}
    for k,b in slopes(p,x):
        a = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=a,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':p.H152_P22*np.exp(a)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'годовщины уведомлений, идея после full и 2019')
