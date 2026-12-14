"""Hierarchical convex QLIKE allocation in inverse variance space."""
import subprocess
import sys
import numpy as np
import pandas as pd
from .krug462_464 import calculate as expert,preflight as prior,warmup,run,K
from .krug150_152 import sums
from .g005_outputs import DATA,ROOT
from .round_report import save


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_mix465.py'],check=True)
    prior()


def expansion(r,y):
    # For q=2w-1 the nonlinear term is -2a/(1+a*q), a=r/(2+r).
    a = r/(2+r)
    if not np.isfinite(a).all() or np.max(abs(a))>1/3+1.e-15:
        raise ValueError('Диапазон')
    t = np.empty((len(a),40))
    t[:,0] = -2*a
    for j in range(1,40):
        t[:,j] = -a*t[:,j-1]
    t[:,0] += r*y
    return t


def optimum(coef,k,center):
    d = coef.copy()
    d[0] += k*(.5-center)
    d[1] += .5*k
    zero = np.polynomial.polynomial.polyval(-1.,d)>=0
    one = np.polynomial.polynomial.polyval(1.,d)<=0
    w = one.astype(float)
    active = ~(zero|one)
    if active.any():
        b = np.ascontiguousarray(d[:,active])
        lo = np.zeros(b.shape[1])
        hi = np.ones_like(lo)
        for _ in range(55):
            mid = (lo+hi)*.5
            right = np.polynomial.polynomial.polyval(2*mid-1,b,tensor=False)<0
            lo = np.where(right,mid,lo)
            hi = np.where(right,hi,mid)
        w[active] = (lo+hi)*.5
    return w


def allocate(p,f1,k):
    f0 = p.H152_P22.to_numpy()
    r = f0/f1-1
    v = expansion(r,p.rv.to_numpy()/f0)
    _,ix,inverse = np.unique(p.date.to_numpy(),return_index=True,return_inverse=True)
    m = optimum(sums(p,v)[:,ix],17,0.)[inverse.reshape(-1)]
    a = optimum(sums(p,v,('ticker',)),k,m)
    f = np.where(a==1,f1,f0/(1+a*r))
    return m,a,f


def calculate(base,period,h,n):
    out = expert(base,period,h,n-3)
    for rule,p in out.items():
        name = f'H{n-3}_{rule}'
        saved = pd.read_parquet(DATA/f'krug_{n-3}/{name}_{period}_h{h}.parquet')
        pd.testing.assert_frame_equal(p,saved,check_exact=True)
        f1 = p[name].to_numpy()
        m,a,f = allocate(p,f1,int(rule[1:]))
        out[rule] = p.assign(market_weight=m,personal_weight=a,F1=f1,**{f'H{n}_{rule}':f})
    return out


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'гармоническая смесь после full и 2019')
    rows = []
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            v = pd.read_parquet(DATA/f'krug_{n}/H{n}_P22_{period}_h{h}.parquet',
                                columns=['market_weight','personal_weight'])
            m,a = v.market_weight,v.personal_weight
            rows.append(dict(h=h,period=period,mean_market=m.mean(),mean_personal=a.mean(),
                             zero_market=m.eq(0).mean(),zero_personal=a.eq(0).mean()))
    save(ROOT/f'krug_{n}'/'WEIGHTS.csv',
         pd.DataFrame(rows).to_csv(index=False),check)
