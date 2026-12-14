"""Частичное объединение коэффициентов по трём непрерывным факторам."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug150_152 import K,ENDS,sums
from .krug159_161 import source
from .state66 import source as raw,design,KEY
from .g005_outputs import DATA,run


@lru_cache(None)
def signals(period,h):
    p = source(period,h)
    j = design(raw(ENDS[period]),p[KEY]).jump_share.fillna(0.).clip(0,1)
    v = pd.read_parquet(DATA/f'krug_141/H141_N22_{period}_h{h}.parquet',columns=KEY+['Z'])
    pd.testing.assert_frame_equal(p[KEY],v[KEY],check_exact=True)
    return p.assign(J=j,V=v.Z.fillna(0.)/np.log(4),E=p.D/(p.M*p.L+p.D))


def warmup():
    for period in ENDS:
        for h in (1,5,22):
            signals(period,h)


def slopes(p,x):
    y = (p.rv/p.H152_P22).clip(1/8,8).to_numpy()-1
    terms = np.column_stack((x*y[:,None],(x[:,:,None]*x[:,None,:]).reshape(-1,9)))
    eye = np.eye(3)
    def fit(groups,k,prior):
        a = sums(p,terms,groups).T
        return np.linalg.solve(a[:,3:].reshape(-1,3,3)+k*eye,(a[:,:3]+k*prior)[:,:,None])[:,:,0]
    market = fit((),17,0.)
    for k in K:
        yield k,fit(('ticker',),k,market)


def calculate(base,period,h,n):
    p = signals(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    j,v,e = p.J,p.V,p.E
    cols = {165:(j,v,e),166:(j*v,j*e,v*e),167:(j*(1-e),v*(1-e),e)}
    x = np.column_stack(cols[n])
    result = {}
    for k,b in slopes(p,x):
        a = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=a,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   **{f'H{n}_P{k}':p.H152_P22*np.exp(a)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'непрерывные реакции по бумаге, идея после full и 2019')
