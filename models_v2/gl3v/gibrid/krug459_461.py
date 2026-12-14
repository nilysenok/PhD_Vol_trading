"""Variance contrasts with and without sector covariances."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug453_455 import (source,warmup,K,run,regress,aligned,ratio,features,
                          preflight as prior_checks)


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_cov459.py'],check=True)
    prior_checks()


def pieces(data):
    v = np.lib.stride_tricks.sliding_window_view(data,63,axis=0)
    a = v[:,7:8]
    aa = (a*a).sum(-1,keepdims=True)
    raw = v[:,[0,1,2,3,4,5,6,8]]
    res = raw-a*ratio((raw*a).sum(-1,keepdims=True),aa)
    s = np.sqrt((res*res).mean(-1,keepdims=True))
    standardized = ratio(res,s)
    z = standardized[:,:7]
    u = standardized[:,7]
    b = np.linalg.solve(z@z.transpose(0,2,1)+np.eye(7),z@u[...,None])
    component = z*b
    f = component.sum(1)
    e = u-f
    diag = (component**2).sum(1)
    out = np.stack((diag,f*f,e*e,2*f*e),axis=2)
    out[(aa[:,0,0]==0)|(s==0).any((1,2))] = 0
    return out


def contrast(parts,h,n):
    d = parts[:,-h:].mean(1)-parts.mean(1)
    if n==461:
        d[:,0] = d[:,1]-d[:,0]
    elif n not in (459,460):
        raise ValueError(n)
    v = d[:,[int(n==460),2,3]]
    return v/(1+abs(v))


@lru_cache(None)
def tables(period,n):
    out = {h:{} for h in (1,5,22)}
    for t,d in aligned(period).items():
        parts = pieces(d.to_numpy())
        for h in out:
            out[h][t] = pd.DataFrame(contrast(parts,h,n),index=d.index[62:])
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,1,tables(period,n)[h])
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'ковариация отраслей после full и 2019')
