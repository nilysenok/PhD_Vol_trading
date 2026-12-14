"""Sequential confidence in a correction from completed paired forecasts."""
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug435_437 import evaluate,source,warmup,run,K
from .krug186_188 import apply
from .g005_outputs import DATA


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_regulator438.py'],check=True)


def history(q,v):
    daily = q.assign(v=v).groupby('tp').v.mean()
    cumulative = np.r_[0.,np.log1p(daily.to_numpy()).cumsum()]
    return cumulative[daily.index.searchsorted(q.date,side='left')]


def weight(p,f,n):
    if (p.tp<=p.date).any() or p.duplicated(['tp','ticker']).any():
        raise ValueError('Хронология или повтор')
    if n==439:
        from .precision439 import own
        return own(p,f)
    delta = p.rv/p.H152_P22-p.rv/f-np.log(f/p.H152_P22)
    v = (delta/(1+abs(delta))).to_numpy()
    keys = p.assign(s=np.sign(p.B) if n==440 else 1)
    result = np.zeros(len(p))
    for sign,ix in keys.groupby('s').indices.items():
        if sign==0:
            continue
        q = keys.iloc[ix]
        if n!=439:
            result[ix] = history(q,v[ix])
        if n!=438:
            for loc in q.groupby('ticker').indices.values():
                result[ix[loc]] += history(q.iloc[loc],v[ix[loc]])
    if n==440:
        result *= .5
    return -np.expm1(-np.maximum(result,0.))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    out = {}
    for tag,q in evaluate(p,437).items():
        name = f'H437_{tag}'
        old = pd.read_parquet(DATA/f'krug_437/{name}_{period}_h{h}.parquet')
        pd.testing.assert_frame_equal(q,old,check_exact=True)
        a = weight(q,q[name],n)
        b = a*q.B
        pred = apply(q,b)
        np.testing.assert_array_equal(pred[a==0],q.H152_P22[a==0])
        out[tag] = q.assign(B=b,b1=a,b2=a,b3=a,**{f'H{n}_{tag}':pred})
    return out


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'доверие к поправке после full и 2019')
