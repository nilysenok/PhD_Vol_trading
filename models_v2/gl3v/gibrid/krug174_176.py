"""Индивидуальные смеси на симплексе по созревшим QLIKE."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug150_152 import K,ENDS,sums
from .krug159_161 import source
from .paket_h37_core import frame,KEY
from .g005_outputs import run

GRID = np.array([(a,b,4-a-b) for a in range(5) for b in range(5-a)])/4


@lru_cache(None)
def combined(period,h):
    p = source(period,h)
    f = frame(period,h)
    pd.testing.assert_frame_equal(p[KEY],f[KEY],check_dtype=False,check_exact=True)
    np.testing.assert_array_equal(p.f_harj,f.HARJ_K14)
    np.testing.assert_array_equal(p.L,f.LightGBM_component)
    return p.assign(A=f.HARJ_K11)


def warmup():
    for period in ENDS:
        for h in (1,5,22):
            combined(period,h)


def verified_product(u,v):
    # Проверяем результат BLAS независимым скалярным свёртыванием.
    expected = np.einsum('ij,jk->ik',u,v,optimize=False)
    if not np.isfinite(expected).all():
        raise ArithmeticError('Недопустимый результат прямой суммы')
    with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
        actual = u@v
    if not np.isfinite(actual).all():
        raise ArithmeticError('Недопустимый результат BLAS')
    np.testing.assert_allclose(actual,expected,rtol=5.e-15,atol=1.e-15)
    return actual


def mixture(p,n):
    x = p[['A','f_harj','L']].to_numpy()
    if not (np.isfinite(x)&(x>0)).all():
        raise ValueError('Масштаб')
    if n==174:
        levels = verified_product(x,GRID.T)
    elif n==175:
        levels = np.exp(verified_product(np.log(x),GRID.T))
    else:
        levels = 1/(verified_product(1/x,GRID.T))
    f = p.C.to_numpy()[:,None]*(p.M.to_numpy()[:,None]*levels+p.D.to_numpy()[:,None])
    z = p.rv.to_numpy()[:,None]/f
    terms = np.column_stack((z-1-np.log(z),np.ones(len(p))))
    market = sums(p,terms).T
    own = sums(p,terms,('ticker',)).T
    avg = market[:,:-1]/np.maximum(market[:,[-1]],1)
    for k in K:
        logw = -(own[:,:-1]+k*avg)/np.sqrt(own[:,[-1]]+k)
        w = np.exp(logw-logw.max(axis=1,keepdims=True))
        w /= w.sum(axis=1,keepdims=True)
        yield k,verified_product(w,GRID),(f*w).sum(axis=1)


def calculate(base,period,h,n):
    p = combined(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return {f'P{k}':p.assign(a=w[:,0],b=w[:,1],c=w[:,2],**{f'H{n}_P{k}':f})
            for k,w,f in mixture(p,n)}


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'индивидуальная смесь на сетке, идея после full и 2019')
