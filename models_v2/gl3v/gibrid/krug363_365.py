"""Локальное изменение диапазона за час до и после сильного движения."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug111_113 import clean,DIR,XG
from .krug159_161 import source,warmup,ENDS,K,run
from .krug273_275 import regress
from .krug342_344 import features


def grid(bars):
    raw = clean(bars)
    positions = pd.Index(np.arange(600,1101,10))
    minute = (raw.index-raw.index.normalize()).total_seconds()/60
    if not minute.isin(positions).all():
        raise ValueError('Свеча вне сетки')
    t = raw.assign(day=raw.index.normalize(),minute=minute)
    a = t.pivot(index='day',columns='minute',values=['r','sq'])
    r = a['r'].reindex(columns=positions).dropna()
    r = r[(r**2).sum(axis=1)>0]
    return r,a['sq'].loc[r.index,positions]


def impulses(r,sq):
    chosen = np.argmax(abs(r[:,6:45]),axis=1)
    peak = r[np.arange(len(r)),chosen+6]
    w = abs(peak)/np.sqrt((r*r).sum(axis=1))
    blocks = np.lib.stride_tricks.sliding_window_view(sq,6,axis=1).sum(axis=2)
    a,b = blocks[:,:39],blocks[:,7:]
    d = np.divide(b-a,b+a,out=np.zeros_like(a),where=b+a>0)
    return chosen,peak,w,d


def peer(frames,ticker,dates,chosen):
    others = np.column_stack([f.reindex(dates).to_numpy()[np.arange(len(dates)),chosen]
                              for name,f in frames.items() if name!=ticker])
    result = np.full(len(dates),np.nan)
    valid = np.isfinite(others).sum(axis=1)>=12
    if valid.any():
        result[valid] = np.nanmedian(others[valid],axis=1)
    return result


@lru_cache(None)
def history(end,tickers):
    info,frames = {},{}
    for t in tickers:
        path = DIR/f'{t}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        bars = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))],
               columns=['timestamp','open','close','high','low'])
        r,sq = grid(bars)
        chosen,peak,w,d = impulses(r.to_numpy(),sq.to_numpy())
        frames[t] = pd.DataFrame(d,index=r.index)
        info[t] = chosen,peak,w
    out = {}
    for t,f in frames.items():
        chosen,peak,w = info[t]
        local = f.to_numpy()[np.arange(len(f)),chosen]*w
        z = {363:local*(peak<0),364:local*(peak>0),365:w*peer(frames,t,f.index,chosen)}
        for n,v in z.items():
            a = pd.Series(v,index=f.index).dropna()
            out[t,n] = a-a.shift().rolling(63).mean()
    return pd.concat(out,axis=1).sort_index()


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    table = history(ENDS[period],tuple(sorted(p.ticker.unique()))).xs(n,axis=1,level=1)
    q,x = features(p,h,table)
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'часовой отклик после движения, после full и 2019')
