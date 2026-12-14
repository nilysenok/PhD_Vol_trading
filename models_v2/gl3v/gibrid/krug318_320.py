"""Связи скачков по предшествующим полным сессиям."""
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug315_317 import raw,target,source,warmup,ENDS,K,run,estimate


def strength(j,lag,offset):
    n,m = j.shape
    def window(v):
        a = np.concatenate((np.zeros_like(v[:1]),v.cumsum(axis=0)))
        stop = (np.arange(n)-offset).clip(0)
        return a[stop]-a[(stop-252).clip(0)]
    y = j.copy()
    x = j.copy()
    if lag:
        x[1:] = j[:-1]
        x[0] = y[0] = 0
    count = (np.arange(n)-offset-lag).clip(0,252)[:,None,None]
    yes = window(x)[:,None,:]
    both = window(y[:,:,None]*x[:,None,:])
    a,b = 1+both,2+yes
    c,d = 1+window(y)[:,:,None]-both,2+count-yes
    num = np.maximum(a*d-c*b,0)
    num[:,np.arange(m),np.arange(m)] = 0
    return num,b*d


def exposure(j,n):
    j = np.asarray(j,dtype=np.int64)
    num,den = strength(j,int(n!=318),0)
    if n==320:
        a,b = strength(j,1,252)
        lower = a*den<num*b
        num,den = np.where(lower,a,num),np.where(lower,b,den)
    w = num/den
    total = w.sum(axis=2)
    hit = (w*j[:,None,:]).sum(axis=2)
    e = np.divide(hit,total,out=np.zeros_like(total),where=total>0)
    for t,i in np.argwhere(abs(e-.5)<1.e-12):
        v = [Fraction(int(a),int(b)) for a,b in zip(num[t,i],den[t,0] if den.shape[1]==1 else den[t,i])]
        ratio = sum(a for a,z in zip(v,j[t]) if z)/sum(v)
        e[t,i] = float(ratio)
        if ratio<Fraction(1,2) and e[t,i]==.5:
            e[t,i] = np.nextafter(.5,0.)
    return e


@lru_cache(None)
def links(period,n):
    p = raw(ENDS[period])
    valid = np.isfinite(p.rv)&np.isfinite(p.jump)&p.date.ge('2014-01-01')
    hit = p.rv.gt(0)&p.jump.ge(p.rv/2)
    j = p.assign(J=hit.astype(float).where(valid)).pivot(index='date',columns='ticker',values='J').dropna().sort_index()
    return pd.DataFrame(exposure(j.to_numpy(),n),index=j.index,columns=j.columns)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    data = links(period,n)
    idx = data.index.searchsorted(p.date,side='left')
    col = data.columns.get_indexer(p.ticker)
    if (col<0).any():
        raise ValueError('Бумага')
    e = np.vstack([np.zeros(len(data.columns)),data.to_numpy()])[idx,col]
    a = (e>0).astype(int)+(e>=.5).astype(int)
    q = p.assign(E=e,gC=0,gP=2*a+(p.state&1),gS=4*a+(p.state&2))
    return estimate(q,target(p),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'парные связи скачков, идея после full и 2019')
