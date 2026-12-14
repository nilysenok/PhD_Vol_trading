"""Связи бумаг фиксируются на ранней валидации."""
import numpy as np
import pandas as pd

from .krug195_197 import priors,warmup,source,run,K
from .krug186_188 import apply


def links(q):
    z = np.log(q.to_numpy())
    if len(z)!=17 or not np.isfinite(z).all():
        raise ValueError('Неполная валидация')
    d = abs(z[:,None]-z[None,:])
    scale = d.sum(axis=1,keepdims=True)/16
    weights = np.exp(-d/np.where(scale>0,scale,1))*(1-np.eye(17))
    return weights/weights.sum(axis=1,keepdims=True)


def neighbors(p,prior):
    panel = p.assign(u=(p.rv/p.H152_P22).clip(1/8,8)).pivot(
        index='tp',columns='ticker',values='u').dropna().sort_index()
    if not p.tp.gt(p.date).all():
        raise ValueError('Хронология')
    weights = links(prior.reindex(panel.columns))
    r = panel.rolling(63,1).mean().to_numpy()
    q = np.einsum('ij,tj->ti',weights,r)
    g = r.mean(axis=1)
    pos = panel.index.searchsorted(p.date,side='left')
    pos[pos<22] = 0
    idx = panel.columns.get_indexer(p.ticker)
    return np.vstack([np.ones(17),q])[pos,idx],np.r_[1.,g][pos]


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    prior = priors().loc[('T2019' if period=='T2019' else 'full',h,n-54)]
    q,g = neighbors(p,prior)
    out = {}
    for m in K:
        b = np.log((m*q+22)/(m*g+22))
        out[f'P{m}'] = p.assign(priorQ=p.ticker.map(prior),Qpeer=q,Gpeer=g,B=b,**{f'H{n}_P{m}':apply(p,b)})
    return out


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'соседи по валидации, идея после full и 2019')
