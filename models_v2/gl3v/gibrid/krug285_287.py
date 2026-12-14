"""Отклик h1 на сообщения, оценённый на даты запросов всех горизонтов."""
import numpy as np
import pandas as pd

from .krug273_275 import source,warmup,apply,DATA,K,run
from .krug150_152 import sums

X = ['x1','x2','x3']


def response(p,hist):
    x = hist[X].to_numpy()
    y = (hist.rv/hist.H152_P22).clip(1/8,8).to_numpy()-1
    terms = np.column_stack((x*y[:,None],(x[:,:,None]*x[:,None,:]).reshape(-1,9)))
    keys = ['ticker','date','tp']
    q = pd.concat([hist[keys],p[keys]],ignore_index=True)
    mask = np.arange(len(q))<len(hist)
    values = np.vstack([terms,np.zeros((len(p),12))])
    def fit(groups,k,prior):
        a = sums(q,values,groups,mask).T[len(hist):]
        return np.linalg.solve(a[:,3:].reshape(-1,3,3)+k*np.eye(3),(a[:,:3]+k*prior)[:,:,None])[:,:,0]
    market = fit((),17,0.)
    for k in K:
        yield k,fit(('ticker',),k,market)


def previous(n,period,h,k):
    name = f'H{n-6}_P{k}'
    return pd.read_parquet(DATA/f'krug_{n-6}/{name}_{period}_h{h}.parquet')


def calculate(base,period,h,n):
    p = source(period,h)
    old = previous(n,period,h,22)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    pd.testing.assert_frame_equal(old[p.columns],p,check_exact=True)
    x = old[X].to_numpy()
    result = {}
    for k,b in response(p,previous(n,period,1,22)):
        j = ((x*b).sum(axis=1)/np.sqrt(h)).clip(-np.log(2),np.log(2))
        pred = apply(p,j)
        if h==1:
            np.testing.assert_array_equal(pred,previous(n,period,1,k)[f'H{n-6}_P{k}'])
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],**{f'H{n}_P{k}':pred})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'перенос реакции h1, идея после full и 2019')
