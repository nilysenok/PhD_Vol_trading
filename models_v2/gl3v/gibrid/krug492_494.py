"""Market movement during flat stock candles and adjacent response."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug309_311 import bars
from .krug396_398 import (features,market,source,ENDS,warmup,K,run,regress,
                          panels,center,preflight as prior)


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_response492.py'],check=True)
    prior()


def measure(r,m,flag,reverse):
    i,j = (slice(1,None),slice(None,-1)) if reverse else (slice(None,-1),slice(1,None))
    a = m[:,i]*flag[:,i]
    b = r[:,j]*flag[:,i]
    e = (m*m+r*r).sum(1,keepdims=True)
    v = np.stack((a*a,2*a*b,b*b),axis=2).sum(1)
    return v/np.where(e>0,e,1.)


def daily(r,m,flag,reverse):
    a = pd.concat(dict(r=r,m=m,flag=flag),axis=1).sort_index().dropna()
    minutes = (a.index-a.index.normalize()).total_seconds()/60
    if a.index.has_duplicates or not minutes.isin(np.arange(600,1101,10)).all():
        raise ValueError('Сетка')
    a = a[a.groupby(a.index.normalize()).r.transform('size')==51]
    days = a.index.normalize().unique()
    return pd.DataFrame(measure(*(a[k].to_numpy().reshape(-1,51) for k in a),reverse),
                        index=days)


@lru_cache(None)
def history(end,n):
    r = bars(end)
    m = market(r)
    flag = panels(end).xs({492:'F',493:'F',494:'R'}[n],axis=1,level=1)
    return {t:center(daily(r[t],m[t],flag[t],n==493)) for t in r}


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,history(ENDS[period],n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'реакция после паузы акции, после full и 2019')
