"""Совместное обучение отклика на три окна относительных ошибок h1."""
import numpy as np
import pandas as pd

from .krug222_224 import relative,source,warmup,apply,K,run
from .krug165_167 import slopes


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = np.column_stack([b for _,_,_,b in relative(source(period,1),n-3,p)])
    result = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':apply(p,j)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'перенос относительной ошибки h1, идея после full и 2019')
