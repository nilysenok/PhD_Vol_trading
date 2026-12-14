"""Поправка по соседним инструментам без собственного наблюдения."""
import numpy as np
import pandas as pd

from .krug159_161 import source,warmup,run,K
from .krug186_188 import apply


def neighbors(p,n):
    x = {234:np.log(p.H152_P22),235:np.log(p.f_harj/p.L),
         236:(p.state&3).gt(0).astype(float)}[n]
    panel = p.assign(u=(p.rv/p.H152_P22).clip(1/8,8),x=x).pivot(
        index='tp',columns='ticker',values=['u','x']).dropna().sort_index()
    if panel.shape[1]!=34 or not p.tp.gt(p.date).all():
        raise ValueError('Хронология или состав')
    avg = panel.rolling(63,1).mean()
    z = avg.x.to_numpy()
    r = avg.u.to_numpy()
    d = abs(z[:,:,None]-z[:,None,:])
    scale = d.sum(axis=2,keepdims=True)/16
    weights = np.exp(-d/np.where(scale>0,scale,1))*(1-np.eye(17))
    q = (weights*r[:,None,:]).sum(axis=2)/weights.sum(axis=2)
    g = r.mean(axis=1)
    pos = panel.index.searchsorted(p.date,side='left')
    pos[pos<22] = 0
    idx = avg.x.columns.get_indexer(p.ticker)
    return np.vstack([np.ones(17),q])[pos,idx],np.r_[1.,g][pos]


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,g = neighbors(p,n)
    out = {}
    for m in K:
        b = np.log((m*q+22)/(m*g+22))
        out[f'P{m}'] = p.assign(Qpeer=q,Gpeer=g,B=b,**{f'H{n}_P{m}':apply(p,b)})
    return out


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'соседние бумаги, идея после full и 2019')
