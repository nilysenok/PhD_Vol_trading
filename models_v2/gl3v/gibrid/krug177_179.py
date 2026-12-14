"""Индивидуальные веса по нормированному проигрышу относительно базы."""
import numpy as np
import pandas as pd

from .krug150_152 import K,sums
from .krug174_176 import combined,warmup
from .g005_outputs import run


def blend(p,n):
    f = np.column_stack((p.H152_P22,p.C*(p.M*p.A+p.D),p.C*(p.M*p.f_harj+p.D)))
    z = p.rv.to_numpy()[:,None]/f
    q = z-1-np.log(z)
    d = q[:,1:]-q[:,[0]]
    if n==179:
        d = np.tanh(d)
    own = sums(p,np.column_stack((d,d*d)),('ticker',)).T
    market = sums(p,np.column_stack((d,np.ones(len(p))))).T
    avg = market[:,:2]/np.maximum(market[:,[2]],1)
    for k in K:
        score = (own[:,:2]+(k*avg if n!=177 else 0.))/np.sqrt(k+own[:,2:])
        a = np.log([.8,.1,.1])-np.column_stack((np.zeros(len(p)),score))
        w = np.exp(a-a.max(axis=1,keepdims=True))
        w /= w.sum(axis=1,keepdims=True)
        yield k,w,(w*f).sum(axis=1)


def calculate(base,period,h,n):
    p = combined(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return {f'P{k}':p.assign(w0=w[:,0],w1=w[:,1],w2=w[:,2],**{f'H{n}_P{k}':f})
            for k,w,f in blend(p,n)}


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'стягивание к базе по относительной потере, идея после full и 2019')
