"""Common positive shortfall with a uniform partner among the other stocks."""
import subprocess
import sys
import numpy as np
import pandas as pd
from .krug432_434 import source,warmup,run,K,pooled,combine
from .krug150_152 import sums


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_breadth432.py',
                    'tests/gl3v_gibrid/test_partner435.py'],check=True)


def pairs(z):
    if z.shape[1]!=17 or not (np.isfinite(z)&(z>0)).all():
        raise ValueError('Неверные данные')
    r = np.maximum(z-1,0.)
    w = np.minimum(r[:,:,None],r[:,None,:])
    i = np.arange(17)
    w[:,i,i] = 0.
    d = w.sum(axis=2)/16
    others = (r>0).sum(axis=1,keepdims=True)-(r>0)
    prob = (r>0)*others/16
    if (d>r*(1+1e-14)).any() or (d[prob==0]!=0.).any():
        raise ValueError('Границы')
    return d,prob,2*(others>=8).astype(int)+(r>0)


def size(q,d,prob,complete,key):
    def level(by,prior,strength):
        total,count = sums(q,dict(total=d,count=prob),by,complete)
        return (total+strength*prior)/(count+strength)
    a = level((),0.,17)
    g = level((key,),a,17)
    return {k:level(('ticker',key),g,k) for k in K}


def evaluate(p,n):
    z = p.rv/p.H152_P22
    wide = p.assign(z=z).pivot(index='tp',columns='ticker',values='z').dropna()
    d,prob,g = pairs(wide.to_numpy())
    col = wide.columns.get_indexer(p.ticker)
    pos = wide.index.searchsorted(p.date,side='left')
    dates = np.r_[np.datetime64('NaT','ns'),wide.index.to_numpy()][pos]
    q = p.assign(G=np.vstack((np.full((1,17),4),g))[pos,col],U=0,source_date=dates)
    idx = wide.index.get_indexer(p.tp)
    complete = idx>=0
    d,prob = (np.vstack([v,np.zeros(17)])[idx,col] for v in (d,prob))
    values = {}
    for key in ['G','U']:
        values[key+'C'] = pooled(q,z-d,complete,1.,key)
        values[key+'P'] = pooled(q,prob,complete,0.,key)
        values[key+'S'] = size(q,d,prob,complete,key)
    return combine(q,values,n,n-434)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return evaluate(p,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'общая часть пары после full и 2019')
