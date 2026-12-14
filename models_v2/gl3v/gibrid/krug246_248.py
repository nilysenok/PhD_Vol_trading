"""История выходов за пределы двух прогнозов."""
import numpy as np
import pandas as pd

from .krug159_161 import source,warmup,run,K
from .krug165_167 import slopes
from .krug186_188 import apply


def corridor(p,n):
    l = p.C*(p.M*p.L+p.D)
    h = p.C*(p.M*p.f_harj+p.D)
    lo,hi = np.minimum(l,h),np.maximum(l,h)
    sign = p.rv.gt(hi).astype(float)-p.rv.lt(lo).astype(float)
    v = {246:sign,247:np.log(p.rv/p.rv.clip(lo,hi)).clip(-2,2),
         248:sign*np.log(hi/lo).clip(upper=2)}[n]
    if not p.tp.gt(p.date).all() or p.duplicated(['ticker','tp']).any():
        raise ValueError('Хронология')
    x = np.zeros((len(p),3))
    for idx in p.groupby('ticker').indices.values():
        u = idx[np.argsort(p.tp.to_numpy()[idx])]
        z = v.iloc[u]
        past = np.column_stack([z.rolling(k,1).mean() for k in K])
        pos = p.tp.iloc[u].searchsorted(p.date.iloc[idx],side='left')
        x[idx] = np.vstack([np.zeros(3),past])[pos]
    return x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = corridor(p,n)
    result = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':apply(p,j)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'выходы из коридора, идея после full и 2019')
