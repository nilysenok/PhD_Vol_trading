"""Conditional calibration of disagreement with the closed benchmark."""
import subprocess
import sys
import numpy as np
import pandas as pd
from .krug159_161 import source,warmup,run,K
from .krug150_152 import sums
from .krug273_275 import regress,apply


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_score480.py'],check=True)


def design(p):
    u = p.w*p.f_harj+(1-p.w)*p.L
    f = p.H152_P22.to_numpy()
    np.testing.assert_allclose(f,p.C*(p.M*u+p.D),rtol=1.e-12,atol=0.)
    x = np.column_stack((u-p.f_harj,(p.M-1)*u,f-p.M*u))/f[:,None]
    np.testing.assert_allclose(x.sum(1),1-p.f_harj/f,rtol=1.e-12,atol=1.e-14)
    return x/(1+abs(x)),(p.C*p.M*u/f).to_numpy()


def fit(p,x,q,n):
    if n==480:
        return regress(p,x,n)
    ratio = (p.rv/p.H152_P22).to_numpy()
    z = x*q[:,None]
    h = z[:,:,None]*z[:,None,:]
    if n==482:
        h *= ratio[:,None,None]
    elif n!=481:
        raise ValueError(n)
    v = np.column_stack((z*(ratio-1)[:,None],h.reshape(-1,9)))
    def solve(s,k,prior):
        return np.linalg.solve(s[:,3:].reshape(-1,3,3)+k*np.eye(3),
                               (s[:,:3]+k*prior)[:,:,None])[:,:,0]
    market = solve(sums(p,v).T,17,0.)
    own = sums(p,v,('ticker',)).T
    out = {}
    for k in K:
        b = solve(own,k,market)
        a = (x*b).sum(1).clip(-np.log(2),np.log(2))
        out[f'P{k}'] = p.assign(B=a,b1=b[:,0],b2=b[:,1],b3=b[:,2],
            x1=x[:,0],x2=x[:,1],x3=x[:,2],**{f'H{n}_P{k}':apply(p,a)})
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return fit(p,*design(p),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'расхождение с HAR-J после full и 2019')
