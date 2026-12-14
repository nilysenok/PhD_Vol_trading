"""Cross-market innovations with stock-specific trailing sensitivity."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug375_377 import bars,features,source,warmup,ENDS,K,run,regress
from .krug117_119 import markets
from .krug108_110 import history


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_assets441.py'],check=True)


def project(data,n):
    if len(data)<=63:
        return np.empty((0,3))
    v = np.lib.stride_tricks.sliding_window_view(data,64,axis=0)
    # U, C, B, Y against A. Only the first 63 dates fit the projection.
    a = v[:,[4,4,4,5]] if data.shape[1]==6 else v[:,4:5]
    factors = v[:,:4]
    den = (a[:,:,:63]**2).sum(2)
    num = (a[:,:,:63]*factors[:,:,:63]).sum(2)
    coef = np.divide(num,den,out=np.zeros_like(num),where=den>0)
    res = factors-coef[:,:,None]*a
    x,y = res[:,:3],res[:,3:]
    xx = (x[:,:,:63]**2).sum(2)
    xy = (x[:,:,:63]*y[:,:,:63]).sum(2)
    sx = np.sqrt(xx/63)
    sy = np.sqrt((y[:,:,:63]**2).mean(2))
    valid = (den>0).all(axis=1,keepdims=True)&(sx>0)&(sy>0)
    beta = np.divide(xy,xx,out=np.zeros_like(xx),where=valid)
    f = beta*x[:,:,63]
    if n==441:
        num,scale = abs(x[:,:,63]),sx
    elif n==442:
        num,scale = abs(f),sy
    elif n==443:
        num,scale = abs(y[:,:,63]-f)-abs(y[:,:,63]),sy
    else:
        raise ValueError(n)
    out = np.divide(num,scale,out=np.zeros_like(num),where=valid)
    return out.clip(-3,3)


@lru_cache(None)
def aligned(period):
    r = bars(ENDS[period])
    days = r.index.normalize()
    if not ((r.index-days).total_seconds()/60).isin(np.arange(600,1101,10)).all():
        raise ValueError('Шкала')
    y = r.groupby(days).sum(min_count=51)
    u = history(period)
    c,b,a = markets(period)
    common = pd.concat([np.log(u.r/u.e),c,b,a],axis=1,keys=['U','C','B','A']).dropna()
    result = {}
    for ticker in y:
        d = common.join(y[ticker].rename('Y')).dropna().sort_index()
        result[ticker] = d[['U','C','B','Y','A']]
    return result


@lru_cache(None)
def table(period,n):
    result = {}
    for ticker,d in aligned(period).items():
        mat = d.to_numpy()
        result[ticker] = pd.DataFrame(project(mat,n),index=d.index[63:])
    return result


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,table(period,n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'перенос между рынками после full и 2019')
