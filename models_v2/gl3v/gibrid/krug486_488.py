"""Novelty against matured stock-specific forecasts."""
from bisect import bisect_left,bisect_right,insort
import subprocess
import sys
import numpy as np
import pandas as pd
from .krug159_161 import source,warmup,run,K
from .krug273_275 import regress
from .krug480_482 import design


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_novel486.py'],check=True)


def novelty(p,x,n):
    if p.duplicated(['ticker','tp']).any() or not (p.date<p.tp).all():
        raise ValueError('Некорректная история')
    y = np.zeros_like(x,dtype=float)
    dt,tp = p.date.to_numpy(),p.tp.to_numpy()
    for ix in p.groupby('ticker').indices.values():
        idx = ix[np.argsort(tp[ix])]
        count = np.searchsorted(tp[idx],dt[idx],side='left')
        z = x[idx]
        active = count>0
        if n==486:
            means = pd.DataFrame(z).expanding().mean().to_numpy()
            y[idx[active]] = z[active]-means[count[active]-1]
        elif n==487:
            y[idx[active]] = z[active]-z[count[active]-1]
        elif n==488:
            for j,col in enumerate(z.T):
                a = []
                for i in np.argsort(count):
                    m = int(count[i])
                    while len(a)<m:
                        insort(a,col[len(a)])
                    y[idx[i],j] = (bisect_left(a,col[i])+bisect_right(a,col[i])-m)/(m+1)
        else:
            raise ValueError(n)
    return y


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,novelty(p,design(p)[0],n),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'новизна расхождения после full и 2019')
