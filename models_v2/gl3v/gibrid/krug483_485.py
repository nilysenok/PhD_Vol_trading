"""One-sided disagreement and cancellation between sources."""
import subprocess
import sys
import numpy as np
import pandas as pd
from .krug159_161 import source,warmup,run,K
from .krug273_275 import regress


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_split483.py'],check=True)


def split(r,s):
    cancellation = np.where(r*s<0,np.minimum(abs(r),abs(s)),0.)
    np.testing.assert_allclose(2*cancellation,abs(r)+abs(s)-abs(r+s),
                               rtol=1.e-12,atol=1.e-14)
    x = np.column_stack((np.maximum(r,0.),np.maximum(-r,0.),cancellation))
    return x/(1+x)


def design(p,n):
    u = p.w*p.f_harj+(1-p.w)*p.L
    f = p.H152_P22
    a,b,c = (u-p.f_harj)/f,(p.M-1)*u/f,(f-p.M*u)/f
    r,s = {483:(a,b+c),484:(b,a+c),485:(c,a+b)}[n]
    return split(r.to_numpy(),s.to_numpy())


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,design(p,n),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'погашение расхождений после full и 2019')
