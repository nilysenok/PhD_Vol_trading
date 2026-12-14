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
                    'tests/gl3v_gibrid/test_separate462.py'],check=True)
    prior_checks()


def decompose(data,h):
    v = np.lib.stride_tricks.sliding_window_view(data,63+h,axis=0)
    a = v[:,7:8]
    aa = (a[:,:,:63]**2).sum(-1,keepdims=True)
    raw = v[:,[0,1,2,3,4,5,6,8]]
    res = raw-a*ratio((raw[:,:,:63]*a[:,:,:63]).sum(-1,keepdims=True),aa)
    s = np.sqrt((res[:,:,:63]**2).mean(-1,keepdims=True))
    z = ratio(res,s)
    train = z[:,:7,:63]
    b = np.linalg.solve(train@train.transpose(0,2,1)+np.eye(7),train@z[:,7,:63,None])
    components = z[:,:7]*b
    f = components.sum(1)
    e = z[:,7]-f
    diag = (components**2).sum(1)
    return f,e,diag,(aa[:,0,0]==0)|(s==0).any((1,2))


def contrast(data,h,n):
    f,e,diag,invalid = decompose(data,h)
    if n==462:
        a = (f*f,e*e,2*f*e)
    elif n==463:
        a = (np.maximum(f,0)**2,np.minimum(f,0)**2,f*f-diag)
    elif n==464:
        a = (e*e,np.maximum(2*f*e,0),np.minimum(2*f*e,0))
    else:
        raise ValueError(n)
    v = np.column_stack([x[:,63:].mean(1)-x[:,:63].mean(1) for x in a])
    v[invalid] = 0
    return v/(1+abs(v))


@lru_cache(None)
def tables(period,n,h):
    return {t:pd.DataFrame(contrast(d.to_numpy(),h,n),index=d.index[62+h:])
            for t,d in aligned(period).items()}


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,1,tables(period,n,h))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'раздельные окна после full и 2019')
