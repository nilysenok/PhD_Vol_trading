"""Дополнительный риск соседней сессии, при сохранении размера гэпа."""
import numpy as np
import pandas as pd

from .krug261_263 import source,warmup,calendar,run,K
from .krug165_167 import slopes


def adjust(p,minus,plus,n):
    a = p.C*{264:plus,265:minus,266:(minus+plus)/2}[n]/p.H152_P22
    x = np.column_stack((a/(1+a),np.log1p(a),a.clip(upper=1)))
    out = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(0,np.log(2))
        f = p.H152_P22*np.exp(j)
        np.testing.assert_array_equal(f[a==0],p.H152_P22[a==0])
        out[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                 x1=x[:,0],x2=x[:,1],x3=x[:,2],**{f'H{n}_P{k}':f})
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return adjust(p,*calendar(period,h),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'риск соседней сессии, идея после full и 2019')
