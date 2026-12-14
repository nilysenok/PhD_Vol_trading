"""Индивидуальная реакция на сообщения депозитария."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug150_152 import K,ENDS
from .krug159_161 import source
from .krug165_167 import slopes
from .disclosure_state import source as events,audit
from .g005_outputs import run


def messages(d):
    d = d.sort_values('known').copy()
    groups = d.groupby(['isin','ref'])
    old = groups[['record','cash','cancel']].shift()
    same = (old.record.eq(d.record)|(old.record.isna()&d.record.isna()))
    same &= old.cash.eq(d.cash)&old.cancel.eq(d.cancel)
    d['kind'] = np.where(groups.cumcount()==0,0,np.where(same,2,1))
    d['status'] = np.where(d.cancel.eq('True'),0,np.where(d.cash==0,1,2))
    return d


def stream(p,d,n):
    out = np.zeros((len(p),3))
    for ticker,idx in p.groupby('ticker').indices.items():
        g = d[d.ticker==ticker]
        t = p.date.to_numpy()[idx]
        for row in g.itertuples():
            age = (t-row.known.to_datetime64())/np.timedelta64(1,'D')
            good = (age>=0)&(age<22)
            if n==170:
                if row.cancel=='True' or pd.isna(row.record):
                    continue
                good &= t<=row.record.to_datetime64()
            col = row.status if n==169 else row.kind
            out[idx[good],col] += np.exp2(-age[good]/5)
    return np.minimum(out,1.)


@lru_cache(None)
def feed(period):
    return messages(events(ENDS[period]))


def warmup():
    audit()
    for period in ENDS:
        feed(period)
        for h in (1,5,22):
            source(period,h)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = stream(p,feed(period),n)
    result = {}
    for k,b in slopes(p,x):
        a = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=a,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':p.H152_P22*np.exp(a)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'версии уведомлений по бумаге, идея после full и 2019')
