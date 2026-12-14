"""Иерархическое среднее по фазам дневных контрастов."""
import subprocess
import sys
import numpy as np
import pandas as pd

from .krug381_383 import history, K, run, source, warmup
from .krug315_317 import target, estimate
from .krug360_362 import log_steps


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_memory381.py',
                    'tests/gl3v_gibrid/test_phases387.py'],check=True)


def phases(p,h,d):
    ix = d[0].index.searchsorted(p.date,side='left')
    dates = pd.Series(pd.DatetimeIndex([pd.NaT]).append(d[0].index)[ix],index=p.index)
    col = d[0].columns.get_indexer(p.ticker)
    if (col<0).any() or dates.ge(p.date).any():
        raise ValueError('Состав или дата')
    keep = (ix>=h)&((p.date-dates).dt.days.to_numpy()<=7)
    state = np.where(keep,0,8)
    for j,f in enumerate(d):
        value = f.rolling(h).mean().to_numpy()[ix[keep]-1,col[keep]]
        if not np.isfinite(value).all():
            raise ValueError('Неполная история')
        state[keep] += (1<<j)*(value>1.e-12)
    return p.assign(source_date=dates,gC=state,gP=state,gS=state)


def explain(q):
    path = np.column_stack((q.normal0+q.prob0*q.sizeJ0,q.normal+q.prob0*q.sizeJ0,
                            q.normal+q.prob*q.sizeJ0,q.normal+q.prob*q.sizeJ))
    x = log_steps(path)
    np.testing.assert_allclose(x.sum(axis=1).clip(-np.log(2),np.log(2)),q.B,atol=1.e-14)
    return q.assign(x1=x[:,0],x2=x[:,1],x3=x[:,2],b1=1.,b2=1.,b3=1.)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q = phases(p,h,history(period,n-6))
    return {key:explain(v) for key,v in estimate(q,target(q),n).items()}


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'фазы и состав риска после full и 2019')
