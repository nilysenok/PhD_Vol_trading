"""Продолжение и смена знака пересмотров."""
import numpy as np
import pandas as pd

from .krug198_200 import source,history,warmup,apply,slopes,K,run


def align(p,d,n):
    x = np.zeros((len(p),3))
    for ticker,idx in p.groupby('ticker').indices.items():
        past = d.loc[d.ticker.eq(ticker)]
        v = past[['a','b','e']]
        if n==218:
            sm = np.sign(v).rolling(22,1).mean()*v.abs().rolling(22,1).median()
        else:
            product = v*v.shift()
            sm = v.where(product.gt(0) if n==216 else product.lt(0),0.).rolling(22,1).mean()
        pos = past.tp.searchsorted(p.date.iloc[idx],side='left')
        x[idx] = np.vstack((np.zeros(3),sm.to_numpy()))[pos]
    return x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = align(p,history(period),n)
    result = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':apply(p,j)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'устойчивость пересмотров, идея после full и 2019')
