"""Переход между источниками и масштабами дневной волатильности."""
import subprocess
import sys
import numpy as np
import pandas as pd

from .krug381_383 import history, regress, K, run, source, warmup


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_memory381.py',
                    'tests/gl3v_gibrid/test_transfer384.py'],check=True)


def transfer(p,h,a,b):
    if any(not a[0].index.equals(v.index) or not a[0].columns.equals(v.columns) for v in a+b):
        raise ValueError('Несовместимые сетки')
    days = a[0].index
    idx = days.searchsorted(p.date,side='left')
    dates = pd.Series(pd.DatetimeIndex([pd.NaT]).append(days)[idx],index=p.index)
    ok = (idx>=252+h)&((p.date-dates).dt.days.to_numpy()<=7)
    out = np.zeros((len(p),3))
    for ticker,ix in p.groupby('ticker').indices.items():
        i = ix[ok[ix]]
        if not len(i):
            continue
        x,y = [np.column_stack([v[ticker] for v in block]) for block in (a,b)]
        z = x[:-h]
        cross = z[:,:,None]*np.column_stack((z,y[h:]))[:,None,:]
        s = pd.DataFrame(cross.reshape(len(z),18)).rolling(252).sum()
        terms = s.to_numpy()[idx[i]-1-h].reshape(-1,3,6)
        coef = np.linalg.solve(terms[:,:,:3]+np.eye(3),terms[:,:,3:])
        out[i] = np.einsum('ij,ijk->ik',x[idx[i]-1],coef)
    if not np.isfinite(out).all() or dates.ge(p.date).any():
        raise ValueError('Временная граница или число')
    return p.assign(source_date=dates),out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    a,b = {384:(382,381),385:(381,382),386:(383,382)}[n]
    q,x = transfer(p,h,history(period,a),history(period,b))
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'перенос между масштабами после full и 2019')
