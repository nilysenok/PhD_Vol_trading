"""Simultaneous movements in stock bars and volatility index."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug375_377 import bars,features,source,warmup,ENDS,K,run,regress
from .rvi470 import read,verify


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_rvi471.py'],check=True)
    verify()


def threshold(x):
    med = np.median(np.lib.stride_tricks.sliding_window_view(abs(x),3,axis=1),axis=-1)
    return 9*(np.pi/(6-4*np.sqrt(3)+np.pi)*(med**2).mean(1))


def movements(r,z,n):
    l,w = threshold(r),threshold(z)
    valid = np.isfinite(r).all(1)&(l>0)
    valid &= ((valid.sum(1)>=13)&(w>0))[:,None]
    strong = z*z>w[:,None]
    select = {471:strong&(z>0),472:strong&(z<0),473:~strong}[n]
    sq = r*r
    c = np.minimum(sq,l[:,None,:]).sum(1)
    j = (sq>l[:,None,:])&valid[:,None,:]
    return valid,c,j,sq-l[:,None,:],select


def aggregate(r,j,excess,select):
    e = np.where(j[:,1:]&select[:,:,None],excess[:,1:],0.)
    return np.stack([(e*(r[:,1:]<0)).sum(1),(e*(r[:,1:]>0)).sum(1),
                     (e*(j[:,1:].sum(2,keepdims=True)>=2)).sum(1)],axis=-1)


def collect(stock,index,n,operation=aggregate):
    days = index.index
    grid = (days.to_numpy()[:,None]+np.arange(600,1101,10).astype('timedelta64[m]')).ravel()
    r = stock.reindex(grid).to_numpy().reshape(len(days),51,len(stock.columns))
    x = index.to_numpy()
    z = np.log(x[:,1:]/x[:,:-1])
    valid,c,j,exc,select = movements(r,z,n)
    e = operation(r,j,exc,select)
    joint = np.concatenate((e,c[:,:,None]),axis=2)
    return {t:pd.DataFrame(joint[valid[:,i],i],index=days[valid[:,i]])
            for i,t in enumerate(stock.columns)}


def contrast(v,h):
    if len(v)<63+h:
        return v.iloc[0:0,:3]
    z = np.lib.stride_tricks.sliding_window_view(v.to_numpy(),63+h,axis=0)
    a = z[:,:3,63:].mean(2)
    b = z[:,:3,:63].mean(2)
    c = z[:,3:4,:63].mean(2)
    return pd.DataFrame((a-b)/(a+b+c),index=v.index[62+h:])


@lru_cache(None)
def tables(period,n):
    end = ENDS[period]
    return collect(bars(end),read(end)[0],n)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    t = {i:contrast(v,h) for i,v in tables(period,n).items()}
    q,x = features(p,1,t)
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'совместность с RVI после full и 2019')
