"""Влияние общих дат и длины горизонта на индивидуальные наклоны."""
import numpy as np
import pandas as pd

from .krug150_152 import K,sums
from .krug198_200 import source,align,history,warmup,apply
from .g005_outputs import run


def weighted(p,x,n,h):
    y = (p.rv/p.H152_P22).clip(1/8,8).to_numpy()-1
    terms = np.column_stack((x*y[:,None],(x[:,:,None]*x[:,None,:]).reshape(-1,9)))
    eye = np.eye(3)
    def fit(groups,k,prior):
        weight = np.full(len(p),1. if n==213 else 1./h)
        if not groups and n in (213,215):
            weight /= p.groupby('tp').ticker.transform('size').to_numpy()
        a = sums(p,terms*weight[:,None],groups).T
        return np.linalg.solve(a[:,3:].reshape(-1,3,3)+k*eye,(a[:,:3]+k*prior)[:,:,None])[:,:,0]
    market = fit((),17,0.)
    for k in K:
        yield k,fit(('ticker',),k,market)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = align(p,history(period),199)
    result = {}
    for k,b in weighted(p,x,n,h):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':apply(p,j)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'взвешенные наклоны по бумаге, идея после full и 2019')
