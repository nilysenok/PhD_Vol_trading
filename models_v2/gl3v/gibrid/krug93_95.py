"""Множитель по завершённым рыночным ошибкам нескольких сроков."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug66_68 import DATA, HS, read_inputs
from .krug87_89 import RULES

WINDOWS = (1,5,22)


@lru_cache(None)
def pooled(period,h):
    p,_ = read_inputs(period,h)
    parts = []
    for n,rules in RULES.items():
        for rule in rules:
            name = f'H{n}_{rule}'
            d = pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet',
                                columns=[*p.columns,name])
            pd.testing.assert_frame_equal(p,d[p.columns],check_exact=True)
            parts.append(d[name].to_numpy())
    if len(parts)!=9:
        raise ValueError('Ожидалось девять рядов')
    return p.assign(P=np.mean(parts,axis=0))


def observation(p):
    if p.duplicated(['ticker','tp']).any() or not p.tp.gt(p.date).all():
        raise ValueError('Некорректная дата завершения')
    g = (p.rv/p.P).groupby(p.tp)
    v = g.mean().where(g.count()>=12).dropna()
    if not (v.gt(0)&np.isfinite(v)).all():
        raise ValueError('Некорректная рыночная ошибка')
    return np.log(v).clip(-np.log(4.),np.log(4.))


def series(history,h,n):
    if n==93:
        return history[h]
    if n==94:
        return history[5 if h==1 else 1]
    d = pd.concat(history,axis=1,join='inner').sort_index()
    return d.median(axis=1).where(d.min(axis=1).gt(0)|d.max(axis=1).lt(0),0.)


def transfer(p,x,k):
    t = x.index.searchsorted(p.date,side='left')
    values = np.r_[0.,x.rolling(k).mean().fillna(0.).to_numpy()]
    mult = np.exp(.5*values[t])
    last = pd.DatetimeIndex([pd.NaT]).append(x.index)[t]
    if (last>=p.date).any():
        raise ValueError('Преждевременная передача')
    return p.assign(M=mult,last=last,count=t)


def calculate(base,period,h,n):
    history = {j:observation(pooled(period,j)) for j in HS}
    p = pooled(period,h)
    pd.testing.assert_frame_equal(base,p[base.columns],check_exact=True)
    x = series(history,h,n)
    out = {}
    for k in WINDOWS:
        q = transfer(p,x,k)
        q[f'H{n}_N{k}'] = q.P*q.M
        out[f'N{k}'] = q
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(93,94,95))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'N{k}' for k in WINDOWS],calculate,'перенос рыночной ошибки после full и 2019')
