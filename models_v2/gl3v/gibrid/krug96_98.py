"""Поправка по прошлой динамике общих ошибок, не по срезу оценочного года."""
import argparse

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug93_95 import HS, WINDOWS, pooled, observation

RULES = ('OWN','ALL','DIF')


def signals(history,dates,h):
    bank = {}
    for j in HS:
        x = history[j]
        pos = x.index.searchsorted(dates,side='left')
        bank[j] = np.column_stack([np.r_[0.,x.rolling(k).mean().fillna(0.)][pos] for k in WINDOWS])
    arr = list(bank.values())
    return dict(OWN=bank[h],ALL=np.column_stack(arr),
                DIF=np.column_stack([bank[h],bank[1]-bank[22],np.ptp(arr,axis=0)]))


def fit_path(dates,features,obs,n):
    x = np.column_stack([np.ones(len(dates)),features])
    tr = x[dates.get_indexer(obs.date)]
    y = obs.y.to_numpy()
    y = np.clip(y,.25,4)-1 if n==97 else np.log(np.clip(y,.25,4))
    boundary = pd.DatetimeIndex(obs.tp)
    end = boundary.searchsorted(dates,side='left')
    if n==98 and len(boundary):
        unq = boundary.unique()
        cut = np.maximum(0,unq.searchsorted(dates,side='left')-63)
        start = boundary.searchsorted(unq.take(cut))
    else:
        start = np.zeros_like(end)
    def sums(values):
        prefix = np.zeros((len(values)+1,*values.shape[1:]))
        np.cumsum(values,axis=0,out=prefix[1:])
        return prefix[end]-prefix[start]
    gram = sums(tr[:,:,None]*tr[:,None,:])
    rhs = sums(tr*y[:,None])
    beta = np.linalg.solve(gram+22*np.eye(x.shape[1]),rhs[:,:,None])[:,:,0]
    z = np.sum(x*beta,axis=1)
    mult = np.clip(1+z,.5,2) if n==97 else np.exp(np.clip(z,-np.log(2),np.log(2)))
    return pd.Series(mult,index=dates),pd.Series(end-start,index=dates)


def predict(p,history,h,n):
    dates = pd.DatetimeIndex(p.date.unique()).sort_values()
    train = (p.rv/p.P).groupby([p.date,p.tp]).agg(['mean','count']).reset_index()
    obs = train.loc[train['count']>=12].sort_values(['tp','date']).rename(columns={'mean':'y'})
    if not obs.tp.gt(obs.date).all():
        raise ValueError('Нарушена задержка')
    result = {}
    for rule,x in signals(history,dates,h).items():
        m,count = fit_path(dates,x,obs,n)
        part = p.assign(M=p.date.map(m),count=p.date.map(count))
        part[f'H{n}_{rule}'] = part.P*part.M
        result[rule] = part
    return result


def calculate(base,period,h,n):
    history = {j:observation(pooled(period,j)) for j in HS}
    p = pooled(period,h)
    pd.testing.assert_frame_equal(base,p[base.columns],check_exact=True)
    return predict(p,history,h,n)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(96,97,98))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,RULES,calculate,'гребневая регрессия по прошлым ошибкам, идея после full и 2019')
