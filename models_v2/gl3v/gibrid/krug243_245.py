"""Продолжительность непрерывной серии ошибок одного знака."""
import numpy as np
import pandas as pd

from .krug159_161 import source,warmup,run,K
from .krug165_167 import slopes
from .krug186_188 import apply


def streaks(q,p,n):
    u = q.assign(u=np.sign(q.rv-q.H152_P22)).pivot(
        index='tp',columns='ticker',values='u').dropna().sort_index()
    if u.shape[1]!=17 or not q.tp.gt(q.date).all() or not p.ticker.isin(u.columns).all():
        raise ValueError('Вселенная или порядок')
    a = np.column_stack((u,np.sign(u.sum(axis=1))))
    days = np.arange(1,len(a)+1)[:,None]
    def lengths(mask):
        return days-np.maximum.accumulate(np.where(mask,0,days),axis=0)
    up,down = lengths(a>0),lengths(a<0)
    pos = u.index.searchsorted(p.date,side='left')
    col = u.columns.get_indexer(p.ticker)
    def take(k):
        x,y = np.minimum(up,k)/k,np.minimum(down,k)/k
        z = {243:x,244:y,245:(x-y)-(x-y)[:,[-1]]}[n]
        return np.vstack([np.zeros(18),z])[pos,col]
    return np.column_stack([take(k) for k in K])


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = streaks(source(period,1),p,n)
    result = {}
    for k,b in slopes(p,x):
        j = (x*b).sum(axis=1).clip(-np.log(2),np.log(2))
        result[f'P{k}'] = p.assign(B=j,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],
                                   **{f'H{n}_P{k}':apply(p,j)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'серии ошибок, идея после full и 2019')
