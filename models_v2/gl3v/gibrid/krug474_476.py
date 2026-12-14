"""Leading and lagged RVI impulse controls."""
from functools import lru_cache,partial
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug471_473 import (read,bars,features,source,warmup,ENDS,K,run,
                           regress,collect,contrast,threshold,preflight as prior)


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_lag474.py'],check=True)
    prior()


def aligned(r,j,excess,unused,z,n):
    step = {474:0,475:-1,476:1}[n]
    bar = np.arange(1+max(-step,0),51-max(step,0))
    impulse = z[:,bar+step-1]
    sel = (impulse**2>threshold(z)[:,None])
    same = r[:,bar]*impulse[:,:,None]
    e = np.where(j[:,bar]&sel[:,:,None],excess[:,bar],0.)
    return np.stack([(e*(same<0)).sum(1),(e*(same>0)).sum(1),
                     (e*(j[:,bar].sum(2,keepdims=True)>=2)).sum(1)],axis=-1)


@lru_cache(None)
def tables(period,n):
    end = ENDS[period]
    index = read(end)[0]
    v = index.to_numpy()
    z = np.log(v[:,1:]/v[:,:-1])
    return collect(bars(end),index,471,partial(aligned,z=z,n=n))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    t = {i:contrast(v,h) for i,v in tables(period,n).items()}
    q,x = features(p,1,t)
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'сдвиг с RVI после full и 2019')
