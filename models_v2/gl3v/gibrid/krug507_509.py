"""Сочетание профильного уровня с замороженными прогнозами."""
import subprocess
import sys
import numpy as np
import pandas as pd
from .krug159_161 import ENDS,K,source,warmup,run
from .state66 import source as raw


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_memory507.py','tests/gl3v_gibrid/test_amplitude509.py','tests/gl3v_gibrid/test_load508.py'],check=True)


def kernel(h):
    age = np.arange(252)+.5
    k = 1/((h+age)*age**.6)
    return k/k.sum()


def profile(y,j,h):
    if not (np.isfinite(y)&np.isfinite(j)&(y>0)&(j>=0)&(j<=y)).all():
        raise ValueError('Масштаб RV и J')
    w = kernel(h)
    log = np.log(y)
    m = (w*log).sum(axis=1)
    v = (w*(log-m[:,None])**2).sum(axis=1)
    c = y-j
    return np.column_stack([np.exp(m+v/2),
        (w*np.sqrt(c)).sum(axis=1)**2+j.mean(axis=1),
        (w*c).sum(axis=1)+(w*w*j).sum(axis=1)/(w*w).sum()])


def amplitude(y,j,h):
    if not (np.isfinite(y)&(y>0)).all() or (j is not None and not (np.isfinite(j)&(j>=0)&(j<=y)).all()):
        raise ValueError("Шкала входов")
    log = np.log(y)
    m = (kernel(h)*log).sum(axis=1)
    ordered = log[:,::-1]
    d = ordered[:,h:]-ordered[:,:-h]
    mad = np.median(np.abs(d-np.median(d,axis=1,keepdims=True)),axis=1)
    v = .5*(mad/.6744897501960817)**2
    new,old = d[:,h:],d[:,:-h]
    prod = new*old
    b = np.pi/2*np.abs(prod).mean(axis=1)
    z = np.where(prod>0,np.sign(new)*np.minimum(np.abs(new),np.abs(old)),0.)
    return np.column_stack([np.exp(m+v/2),np.exp(m+b/2),np.exp(m)*np.exp(z).mean(axis=1)])


def levels(p,a,h,method=profile):
    out = np.zeros((len(p),3))
    ok = np.zeros(len(p),dtype=bool)
    z = a.loc[a.rv.gt(0)&a.date.ge('2014-01-01')].sort_values(['ticker','date'])
    if z.duplicated(['ticker','date']).any():
        raise ValueError('Дубли')
    for ticker,ix in p.groupby('ticker').indices.items():
        b = z[z.ticker==ticker]
        pos = b.date.searchsorted(p.date.iloc[ix],side='left')
        keep = pos>=252
        if not keep.any():
            continue
        take = pos[keep,None]-1-np.arange(252)
        ok[ix[keep]] = True
        out[ix[keep]] = method(b.rv.to_numpy()[take],b.jump.to_numpy()[take],h)
    return out,ok


def predict(p,x,ok,n):
    u = p.w*p.f_harj+(1-p.w)*p.L
    cm = p.C*p.M
    y = np.where(ok[:,None],x,u.to_numpy()[:,None])
    if not (np.isfinite(y)&(y>0)).all():
        raise ValueError('Прогноз уровня')
    out = {}
    for i,k in enumerate(K):
        f = (p.C*(p.M*(.75*u+.25*y[:,i])+p.D)).where(ok,p.H152_P22)
        out[f'P{k}'] = p.assign(**{f'x{j+1}':y[:,j] for j in range(3)},
                       **{f'b{j+1}':.25*cm if i==j else 0. for j in range(3)},
                       B=np.log(f/p.H152_P22),**{f'H{n}_P{k}':f})
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    if n==507:
        return predict(p,*levels(p,raw(ENDS[period]),h),n)
    if n==508:
        from .load508 import factors
        return predict(p,*factors(p,raw(ENDS[period]),kernel(h)),n)
    if n==509:
        return predict(p,*levels(p,raw(ENDS[period]),h,amplitude),n)
    raise ValueError(n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'профиль уровня, после full и 2019')
