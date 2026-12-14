"""Intraday activity profiles estimated on past valid sessions."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug474_476 import (read,bars,features,source,warmup,ENDS,K,run,
                           regress,contrast,aligned,threshold,preflight as prior)
from .krug471_473 import movements


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_profile477.py'],check=True)
    prior()


def profile(v,ok):
    out = np.full(v.shape,np.nan)
    ix = np.flatnonzero(ok)
    if len(ix)>63:
        x = v[ix]**2
        share = x/x.sum(1,keepdims=True)
        p = np.lib.stride_tricks.sliding_window_view(share,63,axis=0).mean(2)
        out[ix[63:]] = np.sqrt((1+v.shape[1]*p[:-1])/2)
    return out


def normalize(r,z,n):
    valid,_,_,_,_ = movements(r,z,471)
    pr = np.stack([profile(r[:,:,i],ok) for i,ok in enumerate(valid.T)],axis=2)
    pz = profile(z,threshold(z)>0)
    r = np.where(valid[:,None,:]&np.isfinite(pr),r,np.nan)
    z = np.where(np.isfinite(pz),z,np.nan)
    return r/pr if n!=478 else r,z/pz if n!=477 else z


@lru_cache(None)
def tables(period,n):
    end = ENDS[period]
    index,stock = read(end)[0],bars(end)
    days = index.index
    grid = (days.to_numpy()[:,None]+np.arange(600,1101,10).astype('timedelta64[m]')).ravel()
    v = index.to_numpy()
    r = stock.reindex(grid).to_numpy().reshape(len(days),51,len(stock.columns))
    r,z = normalize(r,np.log(v[:,1:]/v[:,:-1]),n)
    valid,c,j,exc,sel = movements(r,z,471)
    e = aligned(r,j,exc,sel,z,474)
    joint = np.concatenate((e,c[:,:,None]),axis=2)
    return {t:pd.DataFrame(joint[valid[:,i],i],index=days[valid[:,i]])
            for i,t in enumerate(stock.columns)}


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    t = {i:contrast(v,h) for i,v in tables(period,n).items()}
    q,x = features(p,1,t)
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'профиль с RVI после full и 2019')
