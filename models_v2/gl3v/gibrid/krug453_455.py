"""Cross-market innovations with stock-specific trailing sensitivity."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug375_377 import bars,features,source,warmup,ENDS,K,run,regress
from .sector_inventory import panels, verify, NAMES


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_sector453.py','tests/gl3v_gibrid/test_precision453.py'],check=True)
    verify()


def ratio(num,den):
    return np.divide(num,den,out=np.zeros_like(num),where=den>0)


def energy(x,y):
    return (x[...,:63]*y[...,:63]).sum(-1,keepdims=True)


def project(data,n):
    if data.shape[1]!=9 or n not in (453,454,455):
        raise ValueError(n)
    if len(data)<64:
        return np.empty((0,3))
    v = np.lib.stride_tricks.sliding_window_view(data,64,axis=0)
    a = v[:,7:8]
    aa = energy(a,a)
    r = v-ratio(energy(v,a),aa)*a
    x,y = r[:,:7],r[:,8:]
    if n==453:
        u = x
        w = np.full(x.shape[:2],1/7)
    else:
        xy,yy = energy(x,y),energy(y,y)
        c = ratio(xy**2,energy(x,x)*yy)[...,0]
        w = ratio(c,c.sum(1,keepdims=True))
        u = x if n==454 else x-ratio(xy,yy)*y
    s = np.sqrt(energy(u,u)[...,0]/63)
    z = ratio(u[...,63],s)
    m = (w*z).sum(1)
    strength = (w*abs(z)).sum(1)
    dispersion = np.sqrt((w*(z-m[:,None])**2).sum(1))
    out = np.column_stack((m,strength,dispersion))
    out[(s==0).any(1)|(aa[:,0,0]==0)] = 0
    return out.clip(-3,3)


@lru_cache(None)
def aligned(period):
    end = ENDS[period]
    r = bars(end)
    days = r.index.normalize()
    if not ((r.index-days).total_seconds()/60).isin(np.arange(600,1101,10)).all():
        raise ValueError('Шкала')
    y = r.groupby(days).sum(min_count=51)
    p = panels(end)[0]
    common = pd.DataFrame({j:np.log(p[j].r/p[j].e) for j in NAMES}).dropna()
    return {i:common.join(y[i].rename('Y')).dropna().sort_index() for i in y}


def table(period,n):
    result = {}
    for ticker,d in aligned(period).items():
        mat = d.to_numpy()
        result[ticker] = pd.DataFrame(project(mat,n),index=d.index[63:])
    return result


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    if n==453:
        from .precision453 import precise
        return precise(p,period,h)
    q,x = features(p,h,table(period,n))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'перенос отраслей после full и 2019')
