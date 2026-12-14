"""Intraday co-exceedances on matched ten-minute intervals."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug375_377 import bars,features,source,warmup,ENDS,K,run,regress


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_sync468.py'],check=True)


def group_energy(sq,limit,n):
    valid = np.isfinite(sq).all(1)&(limit>0)
    valid &= valid.sum(1,keepdims=True)>=13
    exceed = (sq>limit[:,None,:])&valid[:,None,:]
    count = exceed.sum(2,keepdims=True)
    cats = {468:count==1,469:(count>=2)&(count<=5),470:count>=6}
    j = exceed&cats[n]
    c = np.minimum(sq,limit[:,None,:]).sum(1)
    excess = np.where(j,sq-limit[:,None,:],0).sum(1)
    return valid,np.stack((c,j.sum(1),excess),axis=-1)


def daily(r,n):
    days = r.index.normalize().unique().sort_values()
    grid = (days.to_numpy()[:,None]+np.arange(600,1101,10).astype('timedelta64[m]')).ravel()
    if not r.index.isin(grid).all():
        raise ValueError('Шкала')
    data = r.reindex(grid).to_numpy().reshape(len(days),51,len(r.columns))
    med = np.median(np.lib.stride_tricks.sliding_window_view(abs(data),3,axis=1),axis=-1)
    v = np.pi/(6-4*np.sqrt(3)+np.pi)*(med**2).mean(1)
    valid,stats = group_energy(data**2,9*v,n)
    return {t:pd.DataFrame(stats[valid[:,j],j],index=days[valid[:,j]])
            for j,t in enumerate(r.columns)}


def summarize(x):
    c,count,total = x.sum(axis=2).T
    return c/x.shape[2],count/(51*x.shape[2]),np.divide(
        total,count,out=np.zeros_like(total),where=count>0)


def contrast(v,h):
    if len(v)<63+h:
        return v.iloc[0:0]
    z = np.lib.stride_tricks.sliding_window_view(v.to_numpy(),63+h,axis=0)
    c,p,s = summarize(z[:,:,:63])
    a,b,d = summarize(z[:,:,63:])
    x = np.column_stack(((a-c)/(a+c),b-p,(d-s)/(d+s+c/51)))
    return pd.DataFrame(x,index=v.index[62+h:])


@lru_cache(None)
def tables(period,n):
    return daily(bars(ENDS[period]),n)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    t = {i:contrast(v,h) for i,v in tables(period,n).items()}
    q,x = features(p,1,t)
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'одновременные превышения после full и 2019')
